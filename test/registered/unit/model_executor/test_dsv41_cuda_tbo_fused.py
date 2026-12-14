import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.layers.moe import cuda_cp_prepared_moe as packet
from sglang.srt.mem_cache.dsv41_request_window import RequestWindow, window_layout
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout


@pytest.mark.parametrize("rows", [1, 127, 129])
@pytest.mark.parametrize("hidden", [128, 256, 5120])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_typed_packet_and_swizzle_are_byte_exact(rows, hidden, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    q = torch.randn(rows, hidden, device=device).to(torch.float8_e4m3fn)
    scales = torch.randint(
        0, 255, (rows, hidden // 32), dtype=torch.uint8, device=device
    )
    ids = torch.randint(0, 32, (rows, 6), dtype=torch.int32, device=device)
    weights = torch.randn(rows, 6, device=device)
    wire, layout = packet.pack_packet(q, scales, ids, weights)
    prepared, topk = packet.unpack_packet(wire, layout)
    assert wire.shape == (rows, hidden + hidden // 32 + 48)
    torch.testing.assert_close(prepared.data.view(torch.uint8), q.view(torch.uint8))
    torch.testing.assert_close(topk.topk_ids, ids)
    torch.testing.assert_close(topk.topk_weights, weights)
    torch.testing.assert_close(
        prepared.scales.cpu(), packet.swizzle_scales(scales.cpu())
    )
    output = torch.empty_like(wire)
    reused, same_layout = packet.pack_packet(q, scales, ids, weights, out=output)
    assert reused.data_ptr() == output.data_ptr() and same_layout == layout
    torch.testing.assert_close(reused, wire, rtol=0, atol=0)
    from sglang.srt.models.deepseek_v41_cp_tbo import V41CPTBO

    executor, child = object.__new__(V41CPTBO), NS(slot=0)
    workspace = lambda name, shape, dtype: executor._buffer(
        child, name, shape, wire, dtype
    )
    cached, cached_topk = packet.unpack_packet(wire, layout, workspace=workspace)
    repeated, _ = packet.unpack_packet(wire, layout, workspace=workspace)
    assert cached.data.data_ptr() == repeated.data.data_ptr()
    assert cached.scales.data_ptr() == repeated.scales.data_ptr()
    torch.testing.assert_close(
        cached.data.view(torch.uint8), q.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(cached.scales, prepared.scales, rtol=0, atol=0)
    torch.testing.assert_close(cached_topk.topk_ids, ids, rtol=0, atol=0)
    torch.testing.assert_close(cached_topk.topk_weights, weights, rtol=0, atol=0)


@pytest.mark.parametrize(
    "reason", [None, "a2a", "moe_a2a", "reduce", "custom_dispatcher", "hook", "eplb"]
)
def test_prepared_moe_eligibility_preserves_dispatch_and_reduce_contracts(reason):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
        Mxfp4FlashinferCutlassMoEMethod,
    )

    method = object.__new__(Mxfp4FlashinferCutlassMoEMethod)
    method._use_mxfp8_act_scaling = True
    dispatcher = object.__new__(StandardDispatcher)
    dispatcher._pre_dispatch_hooks = NS(
        hook_dict={0: object()} if reason == "hook" else {}
    )
    experts = NS(
        quant_method=method,
        reduce_results=reason == "reduce",
        dispatcher=NS() if reason == "custom_dispatcher" else dispatcher,
    )
    moe = NS(experts=experts, reduce_results=False, _enable_a2a_moe=reason == "moe_a2a")
    with patch(
        "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
        return_value=NS(is_none=lambda: reason != "a2a"),
    ), patch(
        "sglang.srt.runtime_context.get_exec",
        return_value=NS(moe=NS(enable_eplb=reason == "eplb")),
    ):
        assert packet.can_prepare(moe) is (reason is None)


def test_tbo_workspace_reuses_slots_and_grows_without_aliasing():
    from sglang.srt.models.deepseek_v41_cp_tbo import V41CPTBO

    executor = object.__new__(V41CPTBO)
    first, second = NS(slot=0), NS(slot=1)
    like = torch.zeros(1)
    a = executor._buffer(first, "wire", (16, 128), like)
    b = executor._buffer(second, "wire", (16, 128), like)
    assert a.data_ptr() != b.data_ptr()
    small = executor._buffer(first, "wire", (8, 128), like)
    assert small.data_ptr() == a.data_ptr()
    large = executor._buffer(first, "wire", (32, 128), like)
    assert large.data_ptr() != a.data_ptr()
    with patch.object(torch.cuda, "Event", side_effect=object):
        assert executor._event(first, "expert") is executor._event(first, "expert")
        assert executor._event(first, "expert") is not executor._event(second, "expert")


@pytest.mark.parametrize("consumer", ["full", "logprob"])
@pytest.mark.parametrize(
    "case", ["cold_short", "cold_128", "cold_long", "cached", "cp", "graph", "spec"]
)
def test_tail_readers_only_allow_complete_cold_short_history(consumer, case):
    from sglang.srt.models import deepseek_v4
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

    n = 129 if case == "cold_long" else 128 if case == "cold_128" else 17
    batch = NS(
        extend_seq_lens_cpu=[n],
        extend_prefix_lens_cpu=[16 if case == "cached" else 0],
        spec_info=NS() if case == "spec" else None,
        capture_hidden_mode=(
            CaptureHiddenMode.FULL if consumer == "full" else CaptureHiddenMode.NULL
        ),
        return_logprob=consumer == "logprob",
        extend_logprob_start_lens_cpu=[0],
    )
    method = deepseek_v4.DeepseekV4Model._check_late_layer_tail_readers
    with patch.object(
        deepseek_v4, "is_cp_active", return_value=case == "cp"
    ), patch.object(
        deepseek_v4, "is_in_breakable_cuda_graph", return_value=case == "graph"
    ):
        if case in ("cold_short", "cold_128"):
            method(NS(dspark_layers_to_capture=None), batch)
        else:
            with pytest.raises(ValueError, match="decoder SWA bounded replay"):
                method(NS(dspark_layers_to_capture=None), batch)


@pytest.mark.parametrize("padded", [False, True])
def test_prepared_q_consumer_does_not_recompute_and_populates_padded_heads(padded):
    from sglang.srt.models import deepseek_v4
    from sglang.srt.models.deepseek_v41_cp_tbo import PreparedCPAttention

    tree = ast.parse(Path(deepseek_v4.__file__).read_text())
    branch = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "cp_prepared is not None"
    )
    end = next(
        i
        for i, node in enumerate(branch.body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "stream"
            for target in node.targets
        )
    )
    block = compile(
        ast.Module(body=branch.body[:end], type_ignores=[]),
        deepseek_v4.__file__,
        "exec",
    )
    q = torch.randn(3, 8, 16)
    q_padded = torch.zeros(3, 32, 16) if padded else None
    q_out = q_padded[:, :8] if padded else None
    linear = MagicMock(side_effect=AssertionError("Prepared Q must not recompute Q-B"))
    scope = dict(
        cp_prepared=PreparedCPAttention(torch.ones(3, 4), q, torch.empty(1), (), None),
        self=NS(_compute_q_b=linear),
        positions=torch.arange(3),
        q_padded=q_padded,
        q_out=q_out,
    )
    exec(block, scope)
    torch.testing.assert_close(scope["q"], q, rtol=0, atol=0)
    linear.assert_not_called()
    if padded:
        torch.testing.assert_close(q_padded[:, :8], q, rtol=0, atol=0)
        assert not q_padded[:, 8:].any()


@pytest.mark.parametrize("window", [17, 128])
@pytest.mark.parametrize("floor", [False, True])
def test_fused_indices_equal_torch_for_ragged_groups(window, floor):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    req = torch.tensor([2] * 257 + [5] * 33)
    pos = torch.cat([torch.arange(129, 386), torch.arange(31, 64)])
    lower = torch.tensor([129] * 257 + [31] * 33) if floor else None
    cpu = window_layout(req, pos, window=window, floor=lower, num_groups=3)
    cuda = window_layout(
        req.cuda(),
        pos.cuda(),
        window=window,
        floor=lower.cuda() if lower is not None else None,
        num_groups=3,
    )
    for name in ("indices", "lengths", "history_src", "commit_rows"):
        torch.testing.assert_close(getattr(cuda, name).cpu(), getattr(cpu, name))


@pytest.mark.parametrize("layout", list(KVLayout))
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fused_history_zeroing_and_unique_tail_commit(layout, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    page = 256

    def factory(size, layers):
        return NS(
            size=size,
            kv_layout=layout,
            page_size=page,
            kv_buffer=[
                torch.full(
                    ((size + page - 1) // page, layout.page_bytes(page)),
                    73,
                    dtype=torch.uint8,
                    device=device,
                )
                for _ in range(layers)
            ],
        )

    ring = RequestWindow(
        factory,
        num_slots=3,
        layers=1,
        page_size=page,
        capacity=256,
        workspace_rows=2048,
    )
    req = torch.tensor([1] * 513, device=device)
    pos = torch.arange(513, device=device)
    meta = window_layout(req, pos, num_groups=2)
    bad = window_layout(req, pos, capacity=128, num_groups=2)
    with pytest.raises(ValueError, match="capacity"):
        ring.activate(bad)
    assert ring.layout is None
    with pytest.raises(ValueError, match="capacity"):
        meta.copy_(bad)
    ring.activate(meta)
    source = ring.buffer(0)
    for width, base in (
        (layout.data_bytes, 0),
        (layout.scale_bytes, page * layout.data_bytes),
    ):
        cols = torch.arange(width, device=device)
        history = meta.history_loc[:, None]
        assert not source[history // page, base + history % page * width + cols].any()
        loc = meta.write_loc[:, None].long()
        values = (pos % 251).to(torch.uint8)
        source[loc // page, base + loc % page * width + cols] = values[:, None]
    before = ring.state.kv_buffer[0].clone()
    ring.commit(0)
    expected_tags = torch.full_like(ring.tags[0], -1)
    for position in range(257, 513):
        expected_tags[256 + position % 256] = position
    torch.testing.assert_close(ring.tags[0], expected_tags)
    target = ring.state.kv_buffer[0]
    for width, base in (
        (layout.data_bytes, 0),
        (layout.scale_bytes, page * layout.data_bytes),
    ):
        cols = torch.arange(width, device=device)
        retained = torch.arange(257, 513, device=device)
        loc = (256 + retained % 256)[:, None]
        actual = target[loc // page, base + loc % page * width + cols]
        torch.testing.assert_close(
            actual, (retained % 251).to(torch.uint8)[:, None].expand_as(actual)
        )
    padding = page * layout.bytes_per_token
    torch.testing.assert_close(target[:, padding:], before[:, padding:])
    torch.testing.assert_close(target[0], before[0])
    torch.testing.assert_close(target[2:], before[2:])


@pytest.mark.parametrize("ep_size,ep_rank", [(1, 0), (2, 0), (2, 1), (4, 3), (8, 7)])
@pytest.mark.parametrize("rows", [8, 127, 129])
def test_prepared_packet_directly_consumes_sm120_cutlass_without_requantization(
    ep_size, ep_rank, rows
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.runtime_context import get_parallel

    experts, hidden, intermediate = 4, 256, 256
    w13 = torch.randint(
        -128,
        128,
        (experts, 2 * intermediate, hidden // 2),
        dtype=torch.int8,
        device="cuda",
    )
    w2 = torch.randint(
        -128, 128, (experts, hidden, intermediate // 2), dtype=torch.int8, device="cuda"
    )
    s13 = torch.full(
        (experts, 2 * intermediate, hidden // 32), 120, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    s2 = torch.full(
        (experts, hidden, intermediate // 32), 120, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e8m0fnu)
    qi = runner.FlashInferCutlassMxfp4MoeQuantInfo(
        w13_weight=w13,
        w2_weight=w2,
        w13_weight_scale=s13,
        w2_weight_scale=s2,
        mxfp4_weight_global_scale=torch.ones(experts, device="cuda"),
    )
    config = MoeRunnerConfig(
        num_experts=experts * ep_size,
        num_local_experts=experts,
        hidden_size=hidden,
        intermediate_size_per_partition=intermediate,
        top_k=2,
        activation="silu",
        is_gated=True,
    )
    config.layer = NS(
        moe_tp_size=1, moe_tp_rank=0, moe_ep_size=ep_size, moe_ep_rank=ep_rank
    )
    x = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda") * 0.1
    weights = torch.full((rows, 2), 0.5, device="cuda")
    ids = (
        torch.tensor([[0, 1]] * rows, dtype=torch.int32, device="cuda")
        + ep_rank * experts
    )
    if ep_size > 1:
        ids[::2, 1] = ((ep_rank + 1) % ep_size) * experts
    q, linear = mxfp8_quantize(x, is_sf_swizzled_layout=False, backend="cuda")
    wire, layout = packet.pack_packet(
        q, linear.view(torch.uint8).reshape(rows, -1).contiguous(), ids, weights
    )
    prepared, topk = packet.unpack_packet(wire, layout)
    _, swizzled = mxfp8_quantize(x, is_sf_swizzled_layout=True, backend="cuda")
    torch.testing.assert_close(prepared.scales, swizzled.view(torch.uint8).flatten())
    with get_parallel().override(tp_group=None), patch.object(
        runner, "use_symmetric_memory", return_value=nullcontext()
    ), patch.object(runner, "is_allocation_symmetric", return_value=False):
        reference = runner._fused_experts_flashinfer_mxfp4_cutlass(
            StandardDispatchOutput(x, None, StandardTopKOutput(weights, ids, None)),
            qi,
            config,
        ).hidden_states
        with patch(
            "flashinfer.mxfp8_quantize",
            side_effect=AssertionError("Prepared input must not requantize"),
        ):
            actual = runner._fused_experts_flashinfer_mxfp4_cutlass(
                StandardDispatchOutput(prepared.data, None, topk, prepared), qi, config
            ).hidden_states
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    with get_parallel().override(tp_group=None), patch.object(
        runner, "use_symmetric_memory", return_value=nullcontext()
    ), patch.object(runner, "is_allocation_symmetric", return_value=False):
        _check_prepared_shared_experts(
            x, prepared, topk, qi, config, reference, ep_rank
        )


def _check_prepared_shared_experts(x, prepared, topk, qi, config, reference, ep_rank):
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
        Mxfp4FlashinferCutlassMoEMethod,
    )
    from sglang.srt.models.deepseek_v2 import (
        DeepseekV2MoE,
        maybe_fuse_routed_scale_and_shared_add,
    )

    weight = torch.randn(128, x.shape[1], dtype=torch.bfloat16, device=x.device) * 0.1
    q_weight, scale = mxfp8_quantize(weight, is_sf_swizzled_layout=True, backend="cuda")
    method = object.__new__(Mxfp4FlashinferCutlassMoEMethod)
    method.apply = (
        lambda layer, dispatch: runner._fused_experts_flashinfer_mxfp4_cutlass(
            dispatch, qi, config
        )
    )
    experts = NS(quant_method=method)

    class Shared:
        def __call__(self, hidden, *, gateup_pre_quant=None, **kwargs):
            data, scales = (
                (hidden, None) if gateup_pre_quant is None else gateup_pre_quant
            )
            return fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                data,
                q_weight,
                scale,
                input_scale=scales,
                output_dtype=torch.bfloat16,
                backend="cutlass",
                pin_tactic=True,
            ).repeat(1, x.shape[1] // 128)

    shared = Shared()
    shared_reference = shared(x)
    for shared_mode in ("none", "tp_sharded", "replicated"):
        for scale_in_topk in (False, True):
            experts.should_fuse_routed_scaling_factor_in_topk = scale_in_topk
            moe = NS(
                experts=experts,
                num_fused_shared_experts=0,
                _shared_expert_tp1=shared_mode == "replicated",
                routed_scaling_factor=2.5,
                _adds_replicated_output=lambda: ep_rank == 0,
            )
            if shared_mode != "none":
                moe.shared_experts = shared
            moe._forward_shared_experts = (
                lambda hidden, **kwargs: DeepseekV2MoE._forward_shared_experts(
                    moe, hidden, **kwargs
                )
            )
            expected = maybe_fuse_routed_scale_and_shared_add(
                experts,
                reference.clone(),
                shared_reference.clone() if shared_mode == "tp_sharded" else None,
                moe.routed_scaling_factor,
            )
            if shared_mode == "replicated" and ep_rank == 0:
                expected += shared_reference
            with patch(
                "flashinfer.mxfp8_quantize",
                side_effect=AssertionError(
                    "Prepared routed/shared input must not requantize"
                ),
            ), patch.object(
                fp8_utils,
                "flashinfer_mxfp8_quantize",
                side_effect=AssertionError("Prepared shared input must not requantize"),
            ):
                actual = packet.execute_prepared(moe, prepared, topk)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_packet_preparation_preserves_global_router_rows_and_masks_padding():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    local = torch.randn(128, 128, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(128, device="cuda")
    gate = MagicMock(return_value=torch.randn(256, 4, device="cuda"))
    gate.e_score_correction_bias_vl = None
    moe = NS(
        gate=gate,
        is_hash=True,
        topk=MagicMock(
            return_value=StandardTopKOutput(
                torch.ones(128, 2, device="cuda") / 2,
                torch.zeros(128, 2, dtype=torch.int32, device="cuda"),
                None,
            )
        ),
    )
    wire, layout = packet.prepare_packet(
        moe, local, ids, rank=1, cp_size=2, actual_rows=127
    )
    prepared, topk = packet.unpack_packet(wire, layout)
    scratch = gate.call_args.args[0]
    assert scratch.shape == (256, 128)
    assert not scratch[:128].any()
    torch.testing.assert_close(scratch[128:], local)
    assert moe.topk.call_args.kwargs["input_ids"] is ids
    assert (topk.topk_ids[-1] == -1).all()
    assert not topk.topk_weights[-1].any()


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_cp_source_unpack_preserves_dtype_and_ragged_global_order(cp_size, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from sglang.srt.models.deepseek_v41_cp_tbo import (
        pack_cp_rank_order,
        unpack_cp_sources,
    )

    rows = 257
    kv = torch.randn(rows, 32, dtype=torch.bfloat16, device=device)
    projected = torch.randn(rows, 17, dtype=torch.float32, device=device)
    gate = torch.randn(rows, 17, dtype=torch.float32, device=device)
    fields = (kv, projected, gate)
    widths = tuple((value.shape[1], value.dtype) for value in fields)
    wire = pack_cp_rank_order(
        torch.cat(fields, dim=1), cp_size, (rows + cp_size - 1) // cp_size
    )
    actual = unpack_cp_sources(wire, widths, cp_size, rows)
    for value, expected in zip(actual, fields, strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
        assert value.is_contiguous()
    with pytest.raises(ValueError, match="source layout"):
        unpack_cp_sources(wire, widths, cp_size, wire.shape[0] + 1)


@pytest.mark.parametrize(
    "gate", ["bf16_source", "unified", "high_ratio", "q_head_norm", "tail"]
)
def test_attention_source_preparation_keeps_precision_and_backend_fallbacks(gate):
    from sglang.srt.environ import envs
    from sglang.srt.models.deepseek_v41_cp_tbo import V41CPTBO

    attention = NS(
        _compute_kv_bf16=MagicMock(),
        is_dsv41=True,
        compress_ratio=128 if gate == "high_ratio" else 2,
        q_head_norm=gate == "q_head_norm",
    )
    executor = object.__new__(V41CPTBO)
    child = NS(
        context=NS(
            attn_backend=NS(
                forward_metadata=NS(late_layer_tail=NS() if gate == "tail" else None)
            )
        )
    )
    with patch(
        "sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate.is_unified_kv_triton",
        return_value=gate == "unified",
    ), patch.object(
        envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE,
        "get",
        return_value=gate == "bf16_source",
    ):
        assert executor._prepare_sources(attention, None, child) is None
    attention._compute_kv_bf16.assert_not_called()


@pytest.mark.parametrize("rank", [0, 1, 2, 7])
@pytest.mark.parametrize("logical_counts", [False, True])
def test_tbo_packet_preparation_uses_original_rank_logical_counts(rank, logical_counts):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v41_cp_tbo import V41CPTBO

    counts = [0, 3, 4, 2, 0, 4, 1, 0] if logical_counts else None
    metadata = NS(total_seq_lens=14, per_rank_logical_token=counts)
    x = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    attention = MagicMock(return_value=x)
    attention.attn_tp_size = 1
    attention.maybe_use_decode_attn_tp.return_value = nullcontext()
    layer = NS(
        _init_boundaries=lambda: None,
        hc_cfg=None,
        engram=None,
        self_attn=attention,
        attn_hc=None,
        ffn_hc=None,
        mlp=None,
    )
    child = NS(
        batch=NS(attn_cp_metadata=metadata),
        positions=torch.arange(4, device="cuda"),
        ids=torch.arange(4, device="cuda"),
        state=mhc.HcState(x[:, None]),
        context=NS(attn_backend=NS(token_to_kv_pool=NS(request_window=None))),
    )
    executor = object.__new__(V41CPTBO)
    executor.rank, executor.size = rank, 8
    executor.comm = torch.cuda.Stream()
    executor.group = NS(
        all_gather_into_tensor=lambda output, value: output.copy_(value.repeat(8, 1))
    )
    with patch.object(executor, "_prepare_sources", return_value=None), patch.object(
        mhc, "combine", side_effect=lambda hc, state: state.residual[:, 0]
    ), patch.object(
        mhc,
        "run_attn_post",
        side_effect=lambda hc, output, residual, **kw: mhc.HcState(residual),
    ), patch.object(
        packet, "can_prepare", return_value=True
    ), patch.object(
        packet,
        "prepare_packet",
        side_effect=lambda moe, local, ids, **kw: (local, None),
    ) as prepare:
        executor._attention(NS(), layer, child, False, [])
    expected = counts[rank] if logical_counts else max(0, (14 - rank + 7) // 8)
    assert prepare.call_args.kwargs["actual_rows"] == expected
    assert child.local.shape[0] == 4
    assert child.gathered.shape[0] == 32
    torch.cuda.current_stream().wait_event(child.ready)
    child.gathered.record_stream(torch.cuda.current_stream())


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("rows", [1, 127, 129, 1025])
def test_sm120_source_projection_matches_native_completed_projection(ratio, rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsv4 import exact_padded_projection as native
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.models.deepseek_v41_cp_tbo import V41CPTBO, unpack_cp_sources

    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
    compressor = DeepseekV41Compressor(
        5120, 512, ratio, 1e-6, fused_compress=True
    ).cuda()
    attention = NS(
        _compute_kv_bf16=MagicMock(),
        is_dsv41=True,
        compress_ratio=ratio,
        q_head_norm=False,
        fuse_wqa_wkv=False,
        wkv=lambda value: (value[:, :512], None),
        compressor=compressor,
        _compute_q_a=lambda value, **kw: (value[:, :32], value[:, :32]),
    )
    child = NS(context=NS(attn_backend=NS(forward_metadata=NS(late_layer_tail=None))))
    executor = object.__new__(V41CPTBO)
    executor.size = 1
    executor.comm = torch.cuda.Stream()
    executor.group = NS(
        all_gather_into_tensor=lambda output, value: output.copy_(value)
    )
    with torch.no_grad(), patch.object(
        native,
        "cp_materialize_global_token_order",
        side_effect=lambda value, *args: value,
    ):
        expected = native._local_projection(compressor, x, None, rows)
    with torch.no_grad(), patch(
        "sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate.is_unified_kv_triton",
        return_value=False,
    ), patch.object(
        envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE, "get", return_value=False
    ), patch.object(
        torch, "mm", wraps=torch.mm
    ) as matmul, patch.object(
        compressor, "project", wraps=compressor.project
    ) as project:
        _, _, sources, widths, ready = executor._prepare_sources(attention, x, child)
    torch.cuda.current_stream().wait_event(ready)
    sources.record_stream(torch.cuda.current_stream())
    parts = unpack_cp_sources(sources, widths, 1, rows)
    torch.testing.assert_close(parts[0], x[:, :512], rtol=0, atol=0)
    for actual, reference in zip(
        parts[1:], (value for value in expected if value is not None), strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    if ratio == 1:
        project.assert_not_called()
        assert matmul.call_args.kwargs["out_dtype"] == torch.float32
        assert parts[1].dtype == torch.bfloat16
    else:
        project.assert_called_once()
        assert all(value.dtype == torch.float32 for value in parts[1:])


@pytest.mark.parametrize("rows", [1, 127, 129])
@pytest.mark.parametrize("limit", [None, 6.0])
def test_sm120_h5120_packet_quantizer_and_native_shared_mlp_parity(rows, limit):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 required")
    from flashinfer import mxfp8_quantize
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.models.deepseek_v2 import DeepseekV2MLP

    x = torch.randn(rows, 5120, dtype=torch.bfloat16, device="cuda")
    x *= torch.tensor([0.01, 1.0, 32.0], device="cuda", dtype=torch.bfloat16)[
        torch.arange(rows, device="cuda") % 3, None
    ]
    q, scales = mxfp8_quantize(
        x, is_sf_swizzled_layout=False, alignment=32, backend="cuda"
    )
    wire, layout = packet.pack_packet(
        q,
        scales.view(torch.uint8).reshape(rows, -1).contiguous(),
        torch.zeros(rows, 2, device="cuda", dtype=torch.int32),
        torch.full((rows, 2), 0.5, device="cuda"),
    )
    prepared, _ = packet.unpack_packet(wire, layout)
    native_q, native_scales = fp8_utils.flashinfer_mxfp8_quantize(x)
    torch.testing.assert_close(
        prepared.data.view(torch.uint8), native_q.view(torch.uint8), rtol=0, atol=0
    )
    torch.testing.assert_close(
        prepared.scales, native_scales.view(torch.uint8).flatten(), rtol=0, atol=0
    )

    class Linear:
        def __init__(self, output, hidden):
            self.weight, self.scales = mxfp8_quantize(
                torch.randn(output, hidden, dtype=torch.bfloat16, device="cuda") * 0.1,
                backend="cuda",
            )

        def __call__(self, value):
            data, scale = (
                value if isinstance(value, Mxfp8SwizzledInput) else (value, None)
            )
            output = fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                data,
                self.weight,
                self.scales,
                input_scale=scale,
                output_dtype=torch.bfloat16,
                backend="cutlass",
                pin_tactic=True,
            )
            return output, None

    shared = NS(
        is_replicated=True,
        swiglu_limit=limit,
        allow_fused_down=False,
        use_fused_clamp_act_mul=False,
        gate_up_proj=Linear(256, 5120),
        down_proj=Linear(5120, 128),
        act_fn=lambda value: torch.nn.functional.silu(value[:, :128]) * value[:, 128:],
    )
    with patch.object(
        fp8_utils,
        "flashinfer_mxfp8_quantize",
        wraps=fp8_utils.flashinfer_mxfp8_quantize,
    ) as quantizer:
        expected = DeepseekV2MLP.forward(shared, x)
        assert quantizer.call_count == 2
        quantizer.reset_mock()
        actual = DeepseekV2MLP.forward(shared, prepared.data, gateup_pre_quant=prepared)
        assert quantizer.call_count == 1
        assert quantizer.call_args.args[0].shape == (rows, 128)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layout", list(KVLayout))
def test_fused_window_graph_replay_refreshes_metadata_in_place(layout):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    page, rows = 256, 257

    def factory(size, layers):
        return NS(
            size=size,
            kv_layout=layout,
            page_size=page,
            kv_buffer=[
                torch.full(
                    ((size + page - 1) // page, layout.page_bytes(page)),
                    73,
                    dtype=torch.uint8,
                    device="cuda",
                )
                for _ in range(layers)
            ],
        )

    ring = RequestWindow(
        factory,
        num_slots=3,
        layers=1,
        page_size=page,
        capacity=256,
        workspace_rows=2048,
    )
    meta = window_layout(
        torch.ones(rows, device="cuda", dtype=torch.int64),
        torch.arange(rows, device="cuda"),
        num_groups=2,
    )
    ring.activate(meta)
    values = (torch.arange(rows, device="cuda") % 251).to(torch.uint8)
    locations = meta.write_loc[:, None].long()
    columns = [
        (width, base, torch.arange(width, device="cuda"))
        for width, base in (
            (layout.data_bytes, 0),
            (layout.scale_bytes, page * layout.data_bytes),
        )
    ]

    def run():
        source = ring.buffer(0)
        for width, base, cols in columns:
            source[locations // page, base + locations % page * width + cols] = values[
                :, None
            ]
        ring.commit(0)

    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        run()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    pointers = {
        name: getattr(meta, name).data_ptr()
        for name in meta.__struct_fields__
        if isinstance(getattr(meta, name), torch.Tensor)
    }
    position = torch.arange(500, 500 + rows, device="cuda")
    updated = window_layout(
        torch.full_like(position, 2),
        position,
        floor=torch.full_like(position, 500),
        num_groups=2,
    )
    meta.copy_(updated)
    values.copy_((position % 251).to(torch.uint8))
    graph.replay()
    torch.cuda.synchronize()
    assert all(
        getattr(meta, name).data_ptr() == pointer for name, pointer in pointers.items()
    )
    retained = position[1:]
    target_loc = (512 + retained % 256)[:, None]
    for width, base, cols in columns:
        actual = ring.state.kv_buffer[0][
            target_loc // page, base + target_loc % page * width + cols
        ]
        torch.testing.assert_close(
            actual, (retained % 251).to(torch.uint8)[:, None].expand_as(actual)
        )
    torch.testing.assert_close(ring.tags[0, target_loc[:, 0]], retained)
