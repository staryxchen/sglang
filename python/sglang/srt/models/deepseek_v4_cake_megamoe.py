"""FlashInfer Cake MegaMoE for DeepSeek-V4.1 Flash on SM120 (PP1/TP8/CP8/EP8).

With ``SGLANG_DSV41_SM120_CAKE_MEGAMOE=1``, once warmup and graph capture are
done (``finalize_cuda_graph_capture``), every decoder layer's routed experts
and shared expert are converted into one ``MoEEpMegaLayer`` running the
``sm120_mxfp4_mxfp8_bf16_cake`` megakernel; from then on
``DeepseekV4DecoderLayer._run_moe_ffn_dp_sync`` runs dispatch, the 48 local
experts, the full FP8 shared expert and combine as that one kernel, with the
native router and top-k in front of it.

The conversion is lossless: packed MXFP4 routed bytes and E4M3 shared bytes
are permuted, never requantized, and the power-of-two FP32 block scales
become exact UE8M0 bytes. The shared expert is all-gathered from the eight
TP shards so each rank evaluates it in full. The native copies are released
and all layers share one Cake workspace.

Conversion captures weight-specific graphs for the vendor's exact row counts,
sharing inputs and workspace across serial layer calls, including offloaded
layers. Other row counts still run Cake eagerly.
Original parameters are retired before backend construction to reduce the load
peak; there is no native-FFN fallback after conversion.

The Cake backend is vendored in ``sglang.kernels.cake_kernels.sm120_mxfp4_megamoe``
and runs on the stock FlashInfer 0.7.1 ``moe_ep`` runtime.

``SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS`` keeps selected layers' six-field
transformed weight packs in pinned host memory, sharing one fixed GPU pack.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from typing import TYPE_CHECKING, Optional, Sequence

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayer, DeepseekV4Model

logger = logging.getLogger(__name__)

_NUM_LAYERS = 40
_NUM_EXPERTS = 384
_EP_SIZE = 8
_LOCAL_EXPERTS = _NUM_EXPERTS // _EP_SIZE
_TOP_K = 6
_HIDDEN = 5120
_INTERMEDIATE = 2304
_SWIGLU_LIMIT = 10
_MAX_TOKENS_PER_RANK = 4096
_WARMUP_TOKENS = 16
_WARMUP_SEED = 20261023
_GRAPH_ROWS = (13, 16, 26, 28, 32, 40, 48, 52, 64, 80, 96, 112, 128, 160, 192, 256, 4096)


@dataclasses.dataclass
class _CakeGraph:
    graph: torch.cuda.CUDAGraph
    tensors: object
    output: torch.Tensor


class _CakeGraphState:
    """Model-owned storage; all Cake calls must remain on one serial stream."""

    def __init__(self):
        self.inputs = {}
        self.protocol_latch = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.stream = None

    def check_stream(self):
        stream = torch.cuda.current_stream().cuda_stream
        if self.stream is None:
            self.stream = stream
        elif self.stream != stream:
            raise RuntimeError("Cake shared graph inputs/workspace require one serial stream")

    def latch_protocol(self, cake):
        # The next invocation clears the workspace flag. Preserve it on device
        # before that happens, and fail closed without a host .item() per FFN.
        self.protocol_latch.bitwise_or_(
            cake._workspace.storage["protocol_error"].view(torch.int32)[:1]
        )
        torch._assert_async(
            self.protocol_latch.eq(0).all(), "Cake MegaMoE protocol error"
        )


def _prepare_cake_graphs(cake, state):
    """Qualify each weight-specific graph before accepting serving traffic."""
    from flashinfer.moe_ep import MoEEpTensors

    graphs = {}
    for rows in _GRAPH_ROWS:
        if rows not in state.inputs:
            state.inputs[rows] = MoEEpTensors(
                hidden_states=torch.randn(
                    (rows, _HIDDEN), dtype=torch.bfloat16, device="cuda"
                ),
                topk_ids=(
                    torch.arange(rows * _TOP_K, device="cuda") % _NUM_EXPERTS
                ).reshape(rows, _TOP_K),
                topk_weights=torch.full(
                    (rows, _TOP_K), 1 / _TOP_K, dtype=torch.float32, device="cuda"
                ),
            )
        tensors = state.inputs[rows]
        cake.stage_inputs(tensors, compile_tokens_per_rank=rows)
        expected = cake.compute_staged(output=None).clone()
        if cake._kernel.protocol_error(cake._workspace) != 0:
            raise RuntimeError("Cake protocol error before graph capture")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            cake.stage_inputs(tensors, compile_tokens_per_rank=rows)
            output = cake.compute_staged(output=None)
        graph.replay()
        if cake._kernel.protocol_error(cake._workspace) != 0:
            raise RuntimeError("Cake protocol error during graph qualification")
        if not torch.equal(output.view(torch.uint8), expected.view(torch.uint8)):
            raise RuntimeError(f"Cake graph output differs from eager for {rows} rows")
        graphs[rows] = _CakeGraph(graph, tensors, output)
    return graphs


# ---------------------------------------------------------------------------
# Weight layout: SGLang FlashInfer-CUTLASS (TP8 shared expert) -> Cake
# ---------------------------------------------------------------------------


def _unswizzle_scales(
    sf: torch.Tensor, experts: int, rows: int, scale_cols: int
) -> torch.Tensor:
    """CUTLASS 128x4 swizzled scale-factor bytes to row-major."""
    assert rows % 128 == 0 and scale_cols % 4 == 0
    raw = sf.contiguous().view(torch.uint8)
    assert raw.numel() == experts * rows * scale_cols
    return (
        raw.reshape(experts, rows // 128, scale_cols // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .reshape(experts, rows, scale_cols)
    )


def _swap_halves(raw: torch.Tensor, intermediate: int) -> torch.Tensor:
    """[up; gate] rows to [gate; up]."""
    assert raw.shape[1] == intermediate * 2
    return torch.cat([raw[:, intermediate:], raw[:, :intermediate]], dim=1).contiguous()


def _routed_weights(w13, w2, s13, s2):
    """Packed FP4 W13/W2 bytes and UE8M0 scale bytes of the local experts."""
    experts, hidden, intermediate = _LOCAL_EXPERTS, _HIDDEN, _INTERMEDIATE
    a = (
        w13.detach()
        .contiguous()
        .view(torch.uint8)
        .reshape(experts, 2 * intermediate, hidden // 2)
    )
    b = (
        w2.detach()
        .contiguous()
        .view(torch.uint8)
        .reshape(experts, hidden, intermediate // 2)
    )
    sa = _unswizzle_scales(s13, experts, 2 * intermediate, hidden // 32)
    sb = _unswizzle_scales(s2, experts, hidden, intermediate // 32)
    return (
        _swap_halves(a, intermediate),
        b,
        _swap_halves(sa, intermediate),
        sb,
    )


def _scale_exponents(sf: torch.Tensor) -> torch.Tensor:
    """UE8M0 bytes of block scales that are exact powers of two."""
    if sf.dtype in (torch.uint8, torch.float8_e8m0fnu):
        raw = sf.contiguous().view(torch.uint8)
        assert torch.all(raw != 255), "NaN UE8M0 scale"
        return raw
    assert sf.dtype == torch.float32
    bits = sf.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    assert torch.all(
        (bits > 0) & ((bits & 0x7FFFFF) == 0)
    ), "Scale must be a positive exact power of two"
    assert torch.all((exponent > 0) & (exponent < 255)), "Normal finite scale required"
    return exponent.to(torch.uint8)


def _shared_weights(w13, w2, s13, s2):
    """The full shared expert from the stacked TP shards ``[ranks, ...]``.

    Each rank owns [gate_i; up_i] rows of W13 and the matching columns of W2.
    Native block scales cover 32x32; Cake scales cover one output row x 32.
    """
    ranks, hidden, intermediate = _EP_SIZE, _HIDDEN, _INTERMEDIATE
    local = intermediate // ranks
    assert intermediate % ranks == 0 and local % 32 == 0
    a = w13.contiguous().view(torch.uint8).reshape(ranks, 2, local, hidden)
    b = w2.contiguous().view(torch.uint8).reshape(ranks, hidden, local)
    sa = _scale_exponents(s13).reshape(ranks, 2, local // 32, hidden // 32)
    sb = _scale_exponents(s2).reshape(ranks, hidden // 32, local // 32)
    full_a = a.permute(1, 0, 2, 3).contiguous().reshape(2 * intermediate, hidden)
    full_b = b.permute(1, 0, 2).contiguous().reshape(hidden, intermediate)
    full_sa = (
        sa.permute(1, 0, 2, 3)
        .contiguous()
        .reshape(2 * intermediate // 32, hidden // 32)
        .repeat_interleave(32, dim=0)
        .contiguous()
    )
    full_sb = (
        sb.permute(1, 0, 2)
        .contiguous()
        .reshape(hidden // 32, intermediate // 32)
        .repeat_interleave(32, dim=0)
        .contiguous()
    )
    return full_a, full_b, full_sa, full_sb


def _all_gather_shards(t: torch.Tensor, group) -> torch.Tensor:
    """``[world, *t.shape]`` of every rank's ``t``, gathered as raw bytes."""
    raw = t.detach().contiguous().view(torch.uint8).reshape(-1)
    result = torch.empty(raw.numel() * _EP_SIZE, dtype=torch.uint8, device=raw.device)
    dist.all_gather_into_tensor(result, raw, group=group.device_group)
    return result.view(t.dtype).reshape((_EP_SIZE,) + tuple(t.shape))


def _release(module: torch.nn.Module, names: Sequence[str]) -> None:
    for name in names:
        value = getattr(module, name)
        assert isinstance(value, torch.nn.Parameter) and not value.requires_grad
        value.data = torch.empty(0, dtype=value.dtype, device=value.device)


# ---------------------------------------------------------------------------
# Staged MegaMoE layer
# ---------------------------------------------------------------------------


def _staged_layer_class():
    """``MoEEpMegaLayer`` with a split stage/compute call and a row bucket.

    ``stage_inputs`` stages one invocation with a rank-uniform per-rank row
    bound (``compile_tokens_per_rank``) and ``compute_staged`` launches it;
    ``forward`` (used by ``warmup``) clears the bound first.
    """
    from flashinfer.moe_ep.core.validation.common import (
        MoEEpConfigError,
        ensure_bootstrap_dist_validated,
    )
    from flashinfer.moe_ep.modes.mega_layer import MoEEpMegaLayer

    class StagedMoEEpMegaLayer(MoEEpMegaLayer):
        def __init__(self, *args, **kwargs) -> None:
            self._staged_kernel = None
            self._staged_workspace = None
            self._staged_transformed = None
            super().__init__(*args, **kwargs)

        def forward(self, t, *, workspace=None, return_workspace_view=False):
            set_bucket = getattr(self._kernel, "set_compile_tokens_per_rank", None)
            if set_bucket is not None:
                _, backend_workspace = self._resolve_workspace(workspace)
                set_bucket(backend_workspace, None)
            return super().forward(
                t, workspace=workspace, return_workspace_view=return_workspace_view
            )

        def stage_inputs(self, t, *, workspace=None, compile_tokens_per_rank=None):
            ensure_bootstrap_dist_validated(self._bootstrap)
            if (
                compile_tokens_per_rank is not None
                and compile_tokens_per_rank < t.num_tokens
            ):
                raise MoEEpConfigError(
                    "compile_tokens_per_rank cannot be smaller than the live token count"
                )
            quantize_input = self._resolve_quantize_input(t)
            fleet_params, backend_workspace = self._resolve_workspace(workspace)
            self._kernel.validate_forward(
                t, fleet_params, quantize_input=quantize_input
            )
            transformed_weights = self._get_transformed_weights()
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                self._kernel.validate_capture_ready(
                    backend_workspace, transformed_weights
                )
            set_bucket = getattr(self._kernel, "set_compile_tokens_per_rank", None)
            if set_bucket is None:
                if compile_tokens_per_rank is not None:
                    raise MoEEpConfigError(
                        "backend does not support collective token buckets"
                    )
            else:
                set_bucket(backend_workspace, compile_tokens_per_rank)
            self._kernel.stage_inputs(
                t, backend_workspace, quantize_input=quantize_input
            )
            self._staged_kernel = self._kernel
            self._staged_workspace = backend_workspace
            self._staged_transformed = transformed_weights

        def compute_staged(self, *, output: torch.Tensor | None) -> torch.Tensor:
            if (
                self._staged_kernel is None
                or self._staged_workspace is None
                or self._staged_transformed is None
            ):
                raise MoEEpConfigError(
                    "compute_staged() requires a prior warmup/stage_inputs() call"
                )
            return self._staged_kernel.compute(
                self._staged_workspace, self._staged_transformed, output=output
            )

        def destroy(self) -> None:
            super().destroy()
            self._staged_kernel = None
            self._staged_workspace = None
            self._staged_transformed = None

    return StagedMoEEpMegaLayer


# ---------------------------------------------------------------------------
# Host-resident transformed weight packs (single-slot offloading)
# ---------------------------------------------------------------------------

_OFFLOAD_FIELDS = ("w1_fp4", "w1_sfb", "w2_fp4", "w2_sfb", "w1_b8", "w2_b8")


def _offload_layer_ids(num_layers: int) -> tuple[int, ...]:
    """Parse explicit decoder IDs; never silently change the requested set."""
    raw = envs.SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS.get().strip()
    if not raw:
        return ()
    try:
        layer_ids = tuple(int(value.strip()) for value in raw.split(","))
    except ValueError as error:
        raise ValueError(
            "SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS must be comma-separated integers"
        ) from error
    if len(set(layer_ids)) != len(layer_ids) or any(
        index < 0 or index >= min(20, num_layers) for index in layer_ids
    ):
        raise ValueError(
            "Cake offload layer IDs must be unique and in "
            f"[0, {min(20, num_layers)}), got {layer_ids}"
        )
    return tuple(sorted(layer_ids))


def _rank_offload_layer_ids(
    num_layers: int, world_size: int
) -> tuple[tuple[int, ...], ...]:
    parity = envs.SGLANG_DSV41_CAKE_OFFLOAD_PARITY.get()
    expected = tuple(tuple(range(rank % 2, 20, 2)) for rank in range(world_size))
    if parity:
        if num_layers < 20 or world_size != _EP_SIZE:
            raise ValueError("Parity offload requires eight ranks and at least 20 layers")
        if envs.SGLANG_OPT_DSV41_ENGRAM_PREFETCH.get():
            raise ValueError("Parity offload requires synchronous Engram")
    raw = envs.SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS_BY_RANK.get().strip()
    if not raw:
        return expected if parity else (_offload_layer_ids(num_layers),) * world_size
    if len(raw) > 4096:
        raise ValueError("Cake rank offload configuration exceeds 4096 characters")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate Cake offload rank: {key}")
            result[key] = value
        return result

    mapping = json.loads(raw, object_pairs_hook=unique_pairs)
    if not isinstance(mapping, dict) or set(mapping) != {
        str(rank) for rank in range(world_size)
    }:
        raise ValueError(f"Cake offload mapping must contain ranks 0..{world_size - 1}")
    result = []
    for rank in range(world_size):
        ids = mapping[str(rank)]
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(index) is not int for index in ids)
        ):
            raise ValueError(f"Cake offload rank {rank} needs a nonempty integer list")
        first = 0 if parity else 1
        if len(set(ids)) != len(ids) or any(
            index < first or index >= min(20, num_layers) for index in ids
        ):
            raise ValueError(
                f"Cake rank {rank} offload IDs must be unique and in "
                f"[{first}, {min(20, num_layers)}), got {ids}"
            )
        result.append(tuple(sorted(ids)))
    if len({len(ids) for ids in result}) != 1:
        raise ValueError("Cake rank offload lists must have the same length")
    if parity and tuple(result) != expected:
        raise ValueError(
            "Parity offload requires even ranks=0,2,...18 and odd ranks=1,3,...19"
        )
    return tuple(result)


def _validated_offload_layer_ids(num_layers: int, group) -> tuple[int, ...]:
    error = None
    try:
        rank_layers = _rank_offload_layer_ids(num_layers, group.world_size)
        modes = int(envs.SGLANG_DSV41_CAKE_OFFLOAD_PARITY.get())
        modes |= int(envs.SGLANG_OPT_DSV41_ENGRAM_PREFETCH.get()) << 1
        modes |= int(envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY.get()) << 2
        modes |= int(envs.SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY.get()) << 3
        modes |= int(envs.SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES.get()) << 4
        modes |= int(envs.SGLANG_DSV41_CUDA_TRACK_FULL_PAGE_USE.get()) << 5
        min_tokens = envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get()
        if not 0 <= min_tokens < (1 << 63):
            raise ValueError("Serial encoder SWA folding minimum tokens must be a nonnegative int64")
        values = [0, modes, min_tokens] + [sum(1 << index for index in ids) for ids in rank_layers]
    except (ValueError, TypeError, RecursionError) as exc:
        error = str(exc)
        values = [-1, 0, 0] + [0] * group.world_size
    signature = torch.tensor(values, dtype=torch.int64, device="cpu")
    signatures = [torch.empty_like(signature) for _ in range(group.world_size)]
    dist.all_gather(signatures, signature, group=group.cpu_group)
    if any(item[0].item() < 0 for item in signatures):
        raise ValueError(error or "Invalid Cake offload configuration on another rank")
    if any(not torch.equal(item, signature) for item in signatures):
        raise ValueError("Cake offload configuration differs across EP ranks")
    return rank_layers[group.rank_in_group]


class _CakeWeightStager:
    """Pinned per-layer packs feeding one address-stable GPU pack.

    All six transformed operands share the slot, including routed/shared scales
    and the shared expert. Bind it before warmup encodes TMA descriptors or
    captures graphs. Serving changes bytes, never tensor addresses.

    The serial compute stream waits for ``ready`` before either graph replay or
    eager compute. The copy stream waits for ``consumed`` before overwriting the
    pack, then prefetches the next selected layer. By default the last selected
    layer prefetches the first. Parity mode carries the even group's L0 only
    after the whole L18; the odd group starts L1 at the next L0 entry.
    """

    def __init__(self, layer_ids: tuple[int, ...], hugepage_size: str):
        from sglang.srt.runtime_context import get_stream

        self.layer_ids = layer_ids
        self.parity = envs.SGLANG_DSV41_CAKE_OFFLOAD_PARITY.get()
        if self.parity and layer_ids not in (
            tuple(range(0, 20, 2)), tuple(range(1, 20, 2))
        ):
            raise ValueError("Parity CAKE needs an even/odd ten-layer schedule")
        self.current_layer = -1
        self.next_layer = {
            index: layer_ids[(position + 1) % len(layer_ids)]
            for position, index in enumerate(layer_ids)
        }
        self.hugepage_size = hugepage_size
        self.copy_stream = get_stream("cake_offload")
        self.ready = torch.cuda.Event()
        self.consumed = torch.cuda.Event()
        self.host: dict[int, dict[str, torch.Tensor]] = {}
        self.pack: dict[str, torch.Tensor] = {}
        self.owner: Optional[int] = None
        self.reader: Optional[int] = None
        self.initialized = False
        self.forward_active = False
        self.host_bytes = 0
        self.hugepage_bytes = 0
        self.pack_bytes = 0

    def _alloc_host(self, source: torch.Tensor) -> torch.Tensor:
        from sglang.srt.utils.offloader import empty_hugepage_pinned_like

        host = empty_hugepage_pinned_like(source, self.hugepage_size)
        if host is not None:
            self.hugepage_bytes += host.numel() * host.element_size()
        else:
            host = torch.empty_strided(
                size=source.size(),
                stride=source.stride(),
                dtype=source.dtype,
                device="cpu",
                pin_memory=True,
            )
        if not host.is_pinned():
            raise RuntimeError("Cake offload requires pinned host weights")
        self.host_bytes += host.numel() * host.element_size()
        return host

    def offload(self, index: int, cake) -> None:
        """Bind and byte-qualify a layer's pack before any descriptor exists."""
        if self.initialized or index not in self.layer_ids or index in self.host:
            raise RuntimeError(f"Invalid Cake offload initialization for layer {index}")
        if cake._workspace is not None or cake._staged_transformed is not None:
            raise RuntimeError("Cake offload must bind weights before warmup")
        if cake._weights is not None or cake._mega_config.transformed_weights is not None:
            raise RuntimeError("Cake offload requires exclusively transformed weights")
        transformed = cake._get_transformed_weights()
        host = {}
        for key in _OFFLOAD_FIELDS:
            source = getattr(transformed, key)
            if not source.is_cuda or not source.is_contiguous():
                raise RuntimeError(f"Cake offload operand {index}/{key} is not contiguous CUDA")
            host[key] = self._alloc_host(source)
            host[key].copy_(source)
            if key not in self.pack:
                self.pack[key] = torch.empty_like(source)
                self.pack_bytes += source.numel() * source.element_size()
            target = self.pack[key]
            if target.shape != source.shape or target.dtype != source.dtype:
                raise RuntimeError(f"Cake offload pack mismatch for {index}/{key}")
            target.copy_(host[key], non_blocking=True)
            # Initialization only: qualify the complete CPU round trip, not
            # just a D2D copy. No host synchronization is needed per serving FFN.
            if not torch.equal(target.view(torch.uint8), source.view(torch.uint8)):
                raise RuntimeError(f"Cake offload byte mismatch for {index}/{key}")
        self.host[index] = host
        staged = dataclasses.replace(transformed, **self.pack)
        cake._transformed = staged
        cake._kernel.validate_transformed_weights(
            staged, cake._bootstrap, cake._fleet_params
        )
        if cake._kernel._transformed is not staged:
            raise RuntimeError("Cake backend did not retain the fixed weight pack")

    def finish_initialization(self) -> None:
        if self.initialized or set(self.host) != set(self.layer_ids):
            raise RuntimeError("Incomplete Cake offload initialization")
        # Includes every conversion-time pack write and graph qualification
        # reader. The first serving prefetch inherits this dependency.
        self.consumed.record(torch.cuda.current_stream())
        self.initialized = True

    def begin_forward(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Cake offload requires the eager model runner")
        if not self.initialized or self.forward_active or self.reader is not None:
            raise RuntimeError("Cake offload requires complete, serial model forwards")
        if self.parity:
            if self.owner is not None and not (self.layer_ids[0] == 0 and self.owner == 0):
                raise RuntimeError("Parity forward may only carry the even group's L0")
            self.current_layer = -1
            self.forward_active = True
            return
        if self.owner is None:
            self._prefetch(self.layer_ids[0])
        elif self.owner != self.layer_ids[0]:
            raise RuntimeError(
                f"Cake offload expected first layer {self.layer_ids[0]}, owns {self.owner}"
            )
        self.forward_active = True

    def before_layer(self, index: int) -> None:
        self.current_layer = index
        if self.parity and index == 0 and self.owner is None:
            self._prefetch(self.layer_ids[0])

    def after_layer(self, index: int) -> None:
        if self.parity and index == 18 and self.layer_ids[0] == 0:
            if self.owner is not None or self.reader is not None:
                raise RuntimeError("L18-to-L0 prefetch requires the released even pack")
            self._prefetch(0)

    def _prefetch(self, index: int) -> None:
        boundary = None
        if self.parity:
            boundary = torch.cuda.Event()
            boundary.record(torch.cuda.current_stream())
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.consumed)
            if boundary is not None:
                self.copy_stream.wait_event(boundary)
            with torch.profiler.record_function(
                f"cake_h2d/L{index}_from_L{self.current_layer}"
            ):
                for key in _OFFLOAD_FIELDS:
                    self.pack[key].copy_(self.host[index][key], non_blocking=True)
                self.ready.record(self.copy_stream)
        self.owner = index

    def before_compute(self, index: int, cake) -> None:
        if not self.forward_active or self.reader is not None or self.owner != index:
            raise RuntimeError(
                f"Cake offload ownership violation: layer={index}, "
                f"owner={self.owner}, reader={self.reader}"
            )
        for key in _OFFLOAD_FIELDS:
            if getattr(cake._transformed, key).data_ptr() != self.pack[key].data_ptr():
                raise RuntimeError(f"Cake offload address changed for {index}/{key}")
        torch.cuda.current_stream().wait_event(self.ready)
        self.reader = index

    def after_compute(self, index: int) -> None:
        if self.reader != index or self.owner != index:
            raise RuntimeError(f"Cake offload consumed an unowned layer {index}")
        self.consumed.record(torch.cuda.current_stream())
        self.reader = None
        if self.parity:
            self.owner = None
            if index != self.layer_ids[-1]:
                self._prefetch(self.next_layer[index])
            else:
                self.forward_active = False
            return
        self._prefetch(self.next_layer[index])
        if index == self.layer_ids[-1]:
            self.forward_active = False

    def log_summary(self) -> None:
        from sglang.srt.utils import log_info_on_rank0

        log_info_on_rank0(
            logger,
            f"[cake-offload] layers={list(self.layer_ids)}, "
            f"cpu_pinned_bytes={self.host_bytes}, gpu_slots=1, "
            f"gpu_staging_bytes={self.pack_bytes}, "
            f"hugepage_bytes={self.hugepage_bytes} ({self.hugepage_size or 'disabled'}), "
            f"initialization_bytes=exact, graphs=byte-exact "
            f"{_NUM_LAYERS} layers x {len(_GRAPH_ROWS)} shapes",
        )


# ---------------------------------------------------------------------------
# Conversion and forward
# ---------------------------------------------------------------------------


def _check_topology() -> None:
    from sglang.srt.runtime_context import get_exec, get_parallel

    if get_exec().overlap.enable_two_batch_overlap:
        raise ValueError("Cake MegaMoE requires TBO disabled, with or without weight offload")
    parallel = get_parallel()
    topology = (
        parallel.pp_size,
        parallel.tp_size,
        parallel.attn_cp_size,
        parallel.moe_ep_size,
    )
    if topology != (1, _EP_SIZE, _EP_SIZE, _EP_SIZE):
        raise ValueError(f"Cake MegaMoE needs PP1/TP8/CP8/EP8, got {topology}")
    if get_exec().moe.enable_eplb:
        raise ValueError("Cake MegaMoE does not support EPLB")
    group = parallel.moe_ep_group
    if (
        group.world_size != _EP_SIZE
        or group.rank_in_group != parallel.attn_cp_rank
        or parallel.tp_rank != parallel.attn_cp_rank
    ):
        raise ValueError("Cake MegaMoE needs matching TP/CP/EP ranks")


def _check_layer(decoder: "DeepseekV4DecoderLayer") -> None:
    mlp = decoder.mlp
    experts, shared = mlp.experts, mlp.shared_experts
    assert experts.num_local_experts == _LOCAL_EXPERTS
    assert experts.moe_ep_size == _EP_SIZE
    assert experts.should_fuse_routed_scaling_factor_in_topk
    assert mlp.num_fused_shared_experts == 0 and not mlp._shared_expert_tp1
    assert shared.swiglu_limit == _SWIGLU_LIMIT and mlp.n_shared_experts == 1
    assert experts._dsv4_mxfp4_backend == "flashinfer_cutlass_sm120"
    assert (
        shared.gate_up_proj.weight.dtype
        == shared.down_proj.weight.dtype
        == torch.float8_e4m3fn
    )


def convert_to_cake_megamoe(model: "DeepseekV4Model") -> None:
    """Replace every layer's experts with a staged Cake MegaMoE layer (in place)."""
    from flashinfer.moe_ep import (
        BootstrapConfig,
        FleetParams,
        MegaConfig,
        MoEEpTensors,
    )

    from sglang.kernels.cake_kernels.sm120_mxfp4_megamoe.backend.cake_config import (
        SHARED_EXPERT_FP8_IN_KERNEL,
        Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
    )
    from sglang.kernels.cake_kernels.sm120_mxfp4_megamoe.backend.cake_weights import (
        CakePrequantizedMoEWeightsWithSharedExpert,
    )
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    from sglang.srt.runtime_context import get_parallel

    if not isinstance(model, DeepseekV4Model):
        raise ValueError(
            f"Cake MegaMoE supports DeepSeek-V4 models, got {type(model).__name__}"
        )
    if getattr(model, "_cake_megamoe_ready", False):
        return
    staged_layer = _staged_layer_class()
    _check_topology()
    assert not torch.cuda.is_current_stream_capturing()
    parallel = get_parallel()
    group = parallel.moe_ep_group
    layers = list(model.layers)
    assert [int(layer.layer_id) for layer in layers] == list(range(_NUM_LAYERS))
    offload_layer_ids = _validated_offload_layer_ids(len(layers), group)
    if envs.SGLANG_DSV41_CAKE_OFFLOAD_PARITY.get():
        from sglang.srt.runtime_context import get_exec

        if (
            not model.hc_pre_from_prev_sublayer
            or get_exec().overlap.enable_two_batch_overlap
        ):
            raise ValueError("Parity offload requires the serial hc_pre model runner")
    logger.info(
        "[cake-offload] rank=%d, selected_layers=%s",
        group.rank_in_group,
        list(offload_layer_ids),
    )

    bootstrap = BootstrapConfig(
        world_size=_EP_SIZE,
        rank=group.rank_in_group,
        device=torch.cuda.current_device(),
        process_group=group.device_group,
    )
    fleet = FleetParams(
        num_experts=_NUM_EXPERTS,
        max_tokens_per_rank=_MAX_TOKENS_PER_RANK,
        token_hidden_size=_HIDDEN,
    )
    backend = MegaConfig(
        megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig(
            intermediate_size=_INTERMEDIATE,
            top_k=_TOP_K,
            swiglu_limit=_SWIGLU_LIMIT,
            codec_overflow_blocks=16,
            shared_expert=SHARED_EXPERT_FP8_IN_KERNEL,
            transport_table="lsa_where_reachable",
        ),
        quantize_input=True,
        preprocess_weights=True,
    )
    # Positive finite activations exercise each layer's real descriptors during
    # the eager warmup, after it acquires the common workspace pool.
    generator = torch.Generator(device="cuda").manual_seed(
        _WARMUP_SEED + parallel.world_group.rank
    )
    warmup = MoEEpTensors(
        hidden_states=torch.randn(
            (_WARMUP_TOKENS, _HIDDEN),
            dtype=torch.bfloat16,
            device="cuda",
            generator=generator,
        ),
        topk_ids=(
            torch.arange(_WARMUP_TOKENS * _TOP_K, device="cuda") % _NUM_EXPERTS
        ).reshape(_WARMUP_TOKENS, _TOP_K),
        topk_weights=torch.full(
            (_WARMUP_TOKENS, _TOP_K), 1 / _TOP_K, dtype=torch.float32, device="cuda"
        ),
    )

    stager = (
        _CakeWeightStager(
            offload_layer_ids, envs.SGLANG_DSV41_CAKE_OFFLOAD_HUGEPAGE_SIZE.get()
        )
        if offload_layer_ids
        else None
    )
    if stager is not None:
        # Loading left the checkpoint in the page cache. With a large hugetlb
        # pool that cache fills the remaining normal memory, and the driver
        # allocations behind cudaHostRegister then fail (cudaError 1) even
        # though the hugetlb pages themselves are free. Every rank has finished
        # loading by now, so drop it before the host copies are registered.
        # One rank per host: the page cache is host-wide, and 8 ranks issuing
        # DONTNEED on the same files contend so badly that it takes minutes and
        # frees almost nothing (one process does all 475 GiB in ~15 s).
        import time

        from sglang.srt.layers.engram import drop_checkpoint_page_cache

        world = parallel.world_group
        if world.local_rank == 0:
            start = time.perf_counter()
            files, nbytes = drop_checkpoint_page_cache()
            logger.info(
                "[cake-offload] dropped the page cache of %d checkpoint files "
                "(%.0f GiB) in %.1f s before registering the host copies",
                files,
                nbytes / 2**30,
                time.perf_counter() - start,
            )
        # Nobody registers until the drop is done.
        world.barrier()
    graph_state = _CakeGraphState()
    from sglang.kernels.cake_kernels.sm120_mxfp4_megamoe.backend.cake_quantization import (
        qualify_fused_quantization,
    )

    # Qualification compiles both candidates before any weight-specific
    # graph captures staging. A numerical mismatch is fatal, not fallback.
    fused_div_rn = qualify_fused_quantization()
    torch.cuda.empty_cache()

    workspaces = set()
    for decoder in layers:
        _check_layer(decoder)
        mlp = decoder.mlp
        experts, shared = mlp.experts, mlp.shared_experts
        assert experts._expert_storage_rank == group.rank_in_group
        assert experts._num_local_routed == _LOCAL_EXPERTS
        w13, w2, s13, s2 = _routed_weights(
            experts.w13_weight,
            experts.w2_weight,
            experts.w13_weight_scale_inv,
            experts.w2_weight_scale_inv,
        )
        shared_w13, shared_w2, shared_s13, shared_s2 = _shared_weights(
            _all_gather_shards(shared.gate_up_proj.weight, group),
            _all_gather_shards(shared.down_proj.weight, group),
            _all_gather_shards(shared.gate_up_proj.weight_scale_inv, group),
            _all_gather_shards(shared.down_proj.weight_scale_inv, group),
        )
        weights = CakePrequantizedMoEWeightsWithSharedExpert(
            w13,
            w2,
            s13.view(torch.float8_e8m0fnu),
            s2.view(torch.float8_e8m0fnu),
            shared_w13=shared_w13.view(torch.float8_e4m3fn),
            shared_w2=shared_w2.view(torch.float8_e4m3fn),
            shared_w13_scale=shared_s13.view(torch.float8_e8m0fnu),
            shared_w2_scale=shared_s2.view(torch.float8_e8m0fnu),
        )
        # The canonical pack owns the operands now. Retire the native bindings
        # before constructing/transformation of Cake weights raises the load peak.
        _release(
            experts,
            ["w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"],
        )
        _release(shared.gate_up_proj, ["weight", "weight_scale_inv"])
        _release(shared.down_proj, ["weight", "weight_scale_inv"])
        torch.cuda.empty_cache()
        cake = staged_layer(
            bootstrap=bootstrap, fleet_params=fleet, weights=weights, backend=backend
        )
        cake._kernel.enable_fused_staging(div_rn=fused_div_rn)
        mlp.cake_layer = cake
        del w13, w2, s13, s2, shared_w13, shared_w2, shared_s13, shared_s2, weights

        if stager is not None and int(decoder.layer_id) in offload_layer_ids:
            stager.offload(int(decoder.layer_id), cake)
            mlp.cake_offload = stager

        cake.warmup(warmup)
        if cake._kernel.protocol_error(cake._workspace) != 0:
            raise RuntimeError(
                f"Cake MegaMoE protocol error after warmup of layer {decoder.layer_id}"
            )
        workspaces.add(id(cake._workspace))
        if len(workspaces) != 1:
            raise RuntimeError("Cake MegaMoE layers must share one workspace")
        mlp.cake_graph_state = graph_state
        mlp.cake_graphs = _prepare_cake_graphs(cake, graph_state)
    if stager is not None:
        stager.finish_initialization()
        model._cake_weight_stager = stager
        model._cake_graph_state = graph_state
        stager.log_summary()
    torch.cuda.empty_cache()
    model._cake_max_tokens_per_rank = _MAX_TOKENS_PER_RANK
    model._cake_megamoe_ready = True


def cake_megamoe_ffn(
    decoder: "DeepseekV4DecoderLayer",
    hidden_states: torch.Tensor,
    forward_batch: "ForwardBatch",
    *,
    input_ids: torch.Tensor,
    input_ids_global: torch.Tensor,
) -> torch.Tensor:
    """The routed + shared expert output of the CP-local ``hidden_states``."""
    from flashinfer.moe_ep import MoEEpTensors

    from sglang.srt.models.deepseek_v4 import _every_row_routed, is_cp_active
    from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
    from sglang.srt.runtime_context import get_forward

    assert not torch.cuda.is_current_stream_capturing() and not get_forward().sp_active
    assert hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
    assert hidden_states.shape[1] == _HIDDEN
    rows = hidden_states.shape[0]
    if not 0 <= rows <= _MAX_TOKENS_PER_RANK:
        raise ValueError(
            f"Cake MegaMoE local rows {rows} exceed capacity {_MAX_TOKENS_PER_RANK}"
        )

    mlp = decoder.mlp
    graph_state = mlp.cake_graph_state
    graph_state.check_stream()
    ids = input_ids if is_cp_active(forward_batch) else input_ids_global
    with _every_row_routed(forward_batch, rows):
        num_token_non_padded = forward_batch.moe_num_token_non_padded()
        router_logits = mlp.gate(hidden_states, None)
        if mlp.gate.e_score_correction_bias_vl is not None:
            topk_output = vision_topk(
                mlp, router_logits, ids, num_token_non_padded=num_token_non_padded
            )
        else:
            kwargs = dict(
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=None,
            )
            if getattr(mlp, "is_hash", False):
                kwargs["input_ids"] = ids
            topk_output = mlp.topk(hidden_states, router_logits, **kwargs)
    topk_ids, topk_weights = topk_output.topk_ids, topk_output.topk_weights
    assert topk_ids.shape == topk_weights.shape == (rows, _TOP_K)
    assert topk_ids.dtype == torch.int32 and topk_weights.dtype == torch.float32

    cake = mlp.cake_layer
    offload = getattr(mlp, "cake_offload", None)
    if offload is not None:
        offload.before_compute(int(decoder.layer_id), cake)
    cached = mlp.cake_graphs.get(rows)
    if cached is not None:
        cached.tensors.hidden_states.copy_(hidden_states)
        # copy_ converts the native int32 IDs into the stable int64 graph input.
        cached.tensors.topk_ids.copy_(topk_ids)
        cached.tensors.topk_weights.copy_(topk_weights)
        cached.graph.replay()
        output = cached.output
    else:
        cake.stage_inputs(
            MoEEpTensors(
                hidden_states=hidden_states,
                topk_ids=topk_ids.to(torch.int64),
                topk_weights=topk_weights,
            ),
            compile_tokens_per_rank=rows,
        )
        output = cake.compute_staged(output=None)
    graph_state.latch_protocol(cake)
    if offload is not None:
        offload.after_compute(int(decoder.layer_id))
    return output
