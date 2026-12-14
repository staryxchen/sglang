import os
from copy import copy
from dataclasses import dataclass, replace
from itertools import accumulate
from math import prod
from typing import NamedTuple

import torch

from sglang.srt.layers.cp.utils import prepare_cp_forward
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
)
from sglang.srt.runtime_context import get_forward, get_parallel


def split_request_ranges(lengths, prefixes, cp_size):
    total = sum(lengths)
    alignment = cp_size * cp_size
    cut = total // (2 * alignment) * alignment
    if not cut or total - cut < cp_size:
        return []
    plans = []
    for start, end in ((0, cut), (cut, total)):
        ids, lens, pres = [], [], []
        offset = 0
        for i, (length, prefix) in enumerate(zip(lengths, prefixes, strict=True)):
            left, right = max(start, offset), min(end, offset + length)
            if left < right:
                ids.append(i)
                lens.append(right - left)
                pres.append(prefix + left - offset)
            offset += length
        plans.append((start, end, ids, lens, pres))
    return plans


def pack_cp_rank_order(tokens, cp_size, local_rows):
    padded = tokens.new_zeros(cp_size * local_rows, *tokens.shape[1:])
    padded[: tokens.shape[0]] = tokens
    return (
        padded.view(local_rows, cp_size, *tokens.shape[1:])
        .transpose(0, 1)
        .contiguous()
        .flatten(0, 1)
    )


def unpack_cp_sources(sources, widths, cp_size, total_rows):
    if (
        sources.ndim != 2
        or cp_size <= 0
        or sources.shape[0] % cp_size
        or not 0 <= total_rows <= sources.shape[0]
        or not widths
        or any(width <= 0 for width, _ in widths)
        or sum(width for width, _ in widths) != sources.shape[1]
    ):
        raise ValueError("Invalid CP attention source layout")
    rows = sources.shape[0] // cp_size
    sources = sources.view(cp_size, rows, -1).transpose(0, 1).reshape(sources.shape)
    sources = sources[:total_rows]
    return tuple(
        value.to(dtype).contiguous()
        for value, (_, dtype) in zip(
            sources.split([width for width, _ in widths], dim=1), widths, strict=True
        )
    )


def _device(values, dtype, device):
    return torch.tensor(values, dtype=dtype, pin_memory=device.type == "cuda").to(
        device, non_blocking=True
    )


def make_child_batch(parent, plan, image_token_id, *, pack_metadata=False):
    child = copy(parent)
    start, end, ids, lengths, prefixes = plan
    device = parent.input_ids.device
    index = _device(ids, torch.long, device)
    from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE

    model_ids = getattr(parent, "cp_model_input_ids", parent.input_ids)
    child.input_ids = model_ids[start:end].masked_fill(
        model_ids[start:end] >= MM_PAD_SHIFT_VALUE, image_token_id
    )
    child.positions = parent.positions[start:end]
    child.out_cache_loc = parent.out_cache_loc[start:end]
    for name in ("out_cache_loc_virtual", "encoder_swa_row_floor"):
        value = getattr(parent, name, None)
        if value is not None:
            setattr(child, name, value[start:end])
    child.batch_size = len(ids)
    child.req_pool_indices = parent.req_pool_indices[index]
    cpu_slots = parent.req_pool_indices_cpu
    child.req_pool_indices_cpu = (
        cpu_slots[ids]
        if isinstance(cpu_slots, torch.Tensor)
        else [cpu_slots[i] for i in ids]
    )
    child.rids = [parent.rids[i] for i in ids] if parent.rids else None
    child.extend_seq_lens_cpu = lengths
    child.extend_prefix_lens_cpu = prefixes
    seq_lens = [p + n for p, n in zip(prefixes, lengths, strict=True)]
    child.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    child.extend_num_tokens = end - start
    if pack_metadata:
        starts = list(accumulate(lengths, initial=0))[:-1]
        metadata = _device(
            [*lengths, *prefixes, *starts, *seq_lens, end - start],
            torch.int32,
            device,
        )
        (child.extend_seq_lens, child.extend_prefix_lens,
         child.extend_start_loc, child.seq_lens) = metadata[:-1].view(4, len(ids)).unbind(0)
        child.num_token_non_padded = metadata[-1]
    else:
        child.extend_seq_lens = _device(lengths, torch.int32, device)
        child.extend_prefix_lens = _device(prefixes, torch.int32, device)
        child.extend_start_loc = (
            child.extend_seq_lens.cumsum(0).int() - child.extend_seq_lens
        )
        child.seq_lens = _device(seq_lens, torch.int32, device)
        child.num_token_non_padded = _device(end - start, torch.int32, device)
    child.seq_lens_sum = sum(seq_lens)
    child.orig_seq_lens = child.seq_lens
    child.extend_logprob_start_lens_cpu = lengths
    child.global_num_token_non_padded_cpu = end - start
    child.global_num_tokens_cpu = child.global_num_tokens_gpu = None
    child.attn_cp_metadata = None
    child.tbo_children = None
    child.mm_inputs = None
    child.kv_loc_plan = None
    child.max_seq_len_override = None
    child.tbo_parent_token_range = (start, end)
    for name in (
        "freqs_cis_c4",
        "freqs_cis_c128",
        "cp_model_input_ids",
        "input_ids_global",
    ):
        if hasattr(child, name):
            delattr(child, name)
    prepare_cp_forward(child)
    return child


class PreparedCPAttention(NamedTuple):
    q_lora: torch.Tensor
    q: torch.Tensor
    sources: torch.Tensor
    widths: tuple
    ready: object


@dataclass
class ChildState:
    batch: object
    context: object
    state: object
    positions: torch.Tensor
    ids: torch.Tensor
    global_ids: torch.Tensor
    hashes: object
    local: object = None
    gathered: object = None
    output: object = None
    ready: object = None
    ffn_residual: object = None
    ffn_stats: object = None
    packet_layout: object = None
    slot: int = 0
    attention_input: object = None
    partial: object = None
    expert_ready: object = None
    wire: object = None
    wire_ready: object = None
    engram_rows: object = None
    engram_ready: object = None
    engram_layer: object = None
    comm_workspace: object = None
    replay_selection: object = None


class CPTBOReplayResult(NamedTuple):
    state: object
    tail: object


class V41CPTBO:
    min_prefill_rows = 1024

    def __init__(self):
        parallel = get_parallel()
        self.size, self.rank = parallel.attn_cp_size, parallel.attn_cp_rank
        self.group = parallel.tp_group
        self.comm = torch.cuda.Stream()

    def _buffer(self, child, name, shape, like, dtype=None):
        buffers = getattr(self, "_buffers", None)
        if buffers is None:
            buffers = self._buffers = {}
        key = (getattr(child, "slot", 0), name)
        dtype = like.dtype if dtype is None else dtype
        count = prod(shape)
        buffer = buffers.get(key)
        if (
            buffer is None
            or buffer.numel() < count
            or buffer.dtype != dtype
            or buffer.device != like.device
        ):
            buffer = buffers[key] = torch.empty(count, dtype=dtype, device=like.device)
        return buffer[:count].view(shape)

    def _event(self, child, name):
        events = getattr(self, "_events", None)
        if events is None:
            events = self._events = {}
        key = (getattr(child, "slot", 0), name)
        if key not in events:
            events[key] = torch.cuda.Event()
        return events[key]

    def can_run(self, batch):
        return (
            batch.forward_mode.is_extend_without_speculative()
            and not batch.encoder_swa_replay
            and sum(batch.extend_seq_lens_cpu) >= self.min_prefill_rows
        )

    def _states(self, model, parent, state, hashes):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        backend = get_attn_backend()
        plans = split_request_ranges(
            parent.extend_seq_lens_cpu, parent.extend_prefix_lens_cpu, self.size
        )
        children = []
        for plan in plans:
            start, end = plan[:2]
            batch = make_child_batch(
                parent, plan, model.config.image_token_id,
                pack_metadata=os.getenv("SGLANG_DSV41_CP_TBO_PACK_METADATA", "0") == "1",
            )
            child_backend = copy(backend)
            child_backend.candidate_masks = None
            child_backend.init_forward_metadata(batch, build_decoder_tail=False)
            rows = max(batch.attn_cp_metadata.per_rank_actual_token)
            offset = start // self.size
            packed_ids = pack_cp_rank_order(batch.input_ids, self.size, rows)
            local_positions = pack_cp_rank_order(batch.positions, self.size, rows).view(
                self.size, rows
            )[self.rank]
            child_hashes = None
            if hashes is not None:
                child_hashes = hashes[offset : offset + rows]
            children.append(
                ChildState(
                    batch=batch,
                    context=replace(get_forward_context(), attn_backend=child_backend),
                    state=mhc.HcState(
                        state.residual[offset : offset + rows],
                        (
                            None
                            if state.pre is None
                            else state.pre[offset : offset + rows]
                        ),
                    ),
                    positions=local_positions,
                    ids=packed_ids.view(self.size, rows)[self.rank],
                    global_ids=packed_ids,
                    hashes=child_hashes,
                    slot=len(children),
                )
            )
        return children

    def _prepare_sources(self, attention, x, child):
        from sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate import (
            is_unified_kv_triton,
        )
        from sglang.srt.environ import envs

        if (
            not hasattr(attention, "_compute_kv_bf16")
            or not attention.is_dsv41
            or is_unified_kv_triton()
            or envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
            or attention.compress_ratio not in (0, 1, 2)
            or getattr(attention, "q_head_norm", False)
            or (
                child is not None
                and getattr(
                    child.context.attn_backend.forward_metadata, "late_layer_tail", None
                )
                is not None
            )
        ):
            return None
        qkv = attention.wqkv_a(x)[0] if attention.fuse_wqa_wkv else None
        kv = qkv[:, attention.q_lora_rank :] if qkv is not None else attention.wkv(x)[0]
        fields = [kv]
        if attention.compressor is not None:
            if attention.compress_ratio == 1:
                projected = (
                    torch.mm(
                        x, attention.compressor.wkv.weight.t(), out_dtype=torch.float32
                    ).to(torch.bfloat16),
                    None,
                )
            else:
                projected = attention.compressor.project(x)
            fields.extend(value for value in projected if value is not None)
        widths = tuple((value.shape[1], value.dtype) for value in fields)
        source_dtype = fields[0].dtype
        for value in fields[1:]:
            source_dtype = torch.promote_types(source_dtype, value.dtype)
        source = self._buffer(
            child,
            "source",
            (x.shape[0], sum(width for width, _ in widths)),
            x,
            source_dtype,
        )
        torch.cat(fields, dim=1, out=source)
        workspace = getattr(child, "comm_workspace", None)
        if workspace is None and os.getenv("SGLANG_DSV41_CP_TBO_COMM_WORKSPACE", "0") == "1":
            from sglang.srt.models.deepseek_v41_workspace import DSV41CPTBOWorkspace

            workspace = child.comm_workspace = DSV41CPTBOWorkspace(
                source.device,
                capacity_bytes=max(source.numel() * source.element_size() * self.size,
                                   x.numel() * x.element_size()),
            )
        gathered = (
            workspace.attention_gathers(source, None, self.size)[0]
            if workspace is not None
            else self._buffer(child, "source_gather",
                              (source.shape[0] * self.size, source.shape[1]), source)
        )
        producer = self._event(child, "source_input")
        producer.record(torch.cuda.current_stream())
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(producer)
            source.record_stream(self.comm)
            gathered.record_stream(self.comm)
            self.group.all_gather_into_tensor(gathered, source)
            ready = self._event(child, "source_ready")
            ready.record(self.comm)
        q_lora, q_for_wqb = attention._compute_q_a(x, qkv_a=qkv)
        return q_lora, q_for_wqb, gathered, widths, ready

    def _prefetch_engram(self, layer, child, dependency=None):
        from sglang.srt.environ import envs

        engram = getattr(layer, "engram", None)
        if (
            engram is None
            or not envs.SGLANG_OPT_DSV41_ENGRAM_PREFETCH.get()
            or not hasattr(engram, "prepare_rows")
            or not hasattr(engram, "apply_rows")
        ):
            return
        embed = getattr(engram, "embed", None)
        host_table = getattr(embed, "host_table", None)
        parallel = get_parallel()
        if (
            host_table is None
            or host_table.layout != "per_rank"
            or embed.tp_size <= 1
            or embed.tp_size != parallel.attn_cp_size
            or parallel.tp_group.world_size != embed.tp_size
            or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
            or parallel.tp_group.rank_in_group != parallel.attn_cp_rank
        ):
            return
        if child.engram_rows is not None:
            raise RuntimeError("Previous CP-TBO Engram rows have not been consumed")
        hashes = child.hashes[:, engram.layer_hash_index]
        if not hashes.is_cuda:
            return
        if dependency is None:
            dependency = self._event(child, "engram_input")
            dependency.record(torch.cuda.current_stream())
        with torch.cuda.stream(self.comm), forward_context(child.context):
            self.comm.wait_event(dependency)
            hashes.record_stream(self.comm)
            child.engram_rows = engram.prepare_rows(
                hashes, child.batch, cp_all_tokens=True
            )
            child.engram_rows.record_stream(self.comm)
            child.engram_ready = self._event(child, "engram_ready")
            child.engram_ready.record(self.comm)
        child.engram_layer = engram

    def _prepare_attention(self, model, layer, child, capture_dspark, aux):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        layer._init_boundaries()
        state = child.state.materialized(layer.hc_cfg)
        if layer.engram is not None:
            before = state.residual
            if getattr(child, "engram_rows", None) is not None:
                if child.engram_layer is not layer.engram:
                    raise RuntimeError("CP-TBO Engram prefetch layer mismatch")
                torch.cuda.current_stream().wait_event(child.engram_ready)
                child.engram_rows.record_stream(torch.cuda.current_stream())
                hidden = layer.engram.apply_rows(before, child.engram_rows)
                child.engram_rows = child.engram_layer = None
            else:
                hidden = layer.engram(
                    before,
                    child.hashes[:, layer.engram.layer_hash_index],
                    child.batch,
                    cp_all_tokens=True,
                )
            if model.config.vision_n_layers > 0:
                hidden = torch.where(
                    (child.ids == model.config.image_token_id)[:, None, None],
                    before,
                    hidden,
                )
            state = state.with_residual(hidden)
        if (
            capture_dspark
            and layer.self_attn.layer_id in model.dspark_layers_to_capture
        ):
            aux.append(state.residual.mean(dim=1))
        residual = state.residual
        x = mhc.combine(layer.attn_hc, state)
        stats = state.stats
        state.release()
        with layer.self_attn.maybe_use_decode_attn_tp(child.batch):
            prepared = self._prepare_sources(layer.self_attn, x, child)
            if prepared is not None:
                from sglang.srt.model_executor.forward_context import (
                    get_token_to_kv_pool,
                )

                attention = layer.self_attn
                q_lora, q_linear, sources, widths, ready = prepared
                q_dtype = (
                    torch.float8_e4m3fn
                    if getattr(get_token_to_kv_pool(), "uniform_fp8", False)
                    and not attention.q_head_norm
                    and attention.n_local_heads in (8, 16, 32, 64, 128)
                    else x.dtype
                )
                q_out = self._buffer(
                    child,
                    "q",
                    (x.shape[0], attention.n_local_heads, attention.head_dim),
                    x,
                    q_dtype,
                )
                q = attention._compute_q_b(q_linear, child.positions, q_out)
                prepared = PreparedCPAttention(q_lora, q, sources, widths, ready)
        child.attention_input = (x, residual, stats, prepared)

    def _attention(
        self, model, layer, child, capture_dspark, aux, *, defer_gather=False
    ):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        if getattr(child, "attention_input", None) is None:
            self._prepare_attention(model, layer, child, capture_dspark, aux)
        backend = child.context.attn_backend
        window = backend.token_to_kv_pool.request_window
        if window is not None:
            window.activate(
                backend.forward_metadata.core_attn_metadata.request_window_layout
            )
        x, residual, stats, prepared = child.attention_input
        child.attention_input = None
        with layer.self_attn.maybe_use_decode_attn_tp(child.batch):
            kwargs = {"cp_prepared": prepared} if prepared is not None else {}
            output = layer.self_attn(
                x=x,
                positions=child.positions,
                forward_batch=child.batch,
                defer_all_reduce=False,
                **kwargs,
            )
        state = mhc.run_attn_post(
            layer.attn_hc,
            output,
            residual,
            stats_stream=None,
            next=None,
            world_size=layer.self_attn.attn_tp_size,
            precomputed=stats,
        )
        child.ffn_residual = state.residual
        child.local = mhc.combine(layer.ffn_hc, state)
        child.ffn_stats = state.stats
        state.release()
        from sglang.srt.layers.moe.cuda_cp_prepared_moe import (
            can_prepare,
            prepare_packet,
        )

        wire = child.local
        child.packet_layout = None
        if can_prepare(layer.mlp):
            metadata = child.batch.attn_cp_metadata
            counts = getattr(metadata, "per_rank_logical_token", None)
            local_actual = (
                counts[self.rank]
                if counts is not None
                else max(
                    0,
                    (metadata.total_seq_lens - self.rank + self.size - 1) // self.size,
                )
            )
            wire, child.packet_layout = prepare_packet(
                layer.mlp,
                child.local,
                child.ids,
                rank=self.rank,
                cp_size=self.size,
                actual_rows=local_actual,
                workspace=lambda name, shape, dtype: self._buffer(
                    child, name, shape, child.local, dtype
                ),
            )
        child.wire = wire
        child.wire_ready = self._event(child, "moe_input")
        child.wire_ready.record(torch.cuda.current_stream())
        if not defer_gather:
            self._start_moe_gather(child)

    def _start_moe_gather(self, child):
        wire = child.wire
        child.gathered = self._buffer(
            child, "moe_gather", (wire.shape[0] * self.size, wire.shape[1]), wire
        )
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(child.wire_ready)
            wire.record_stream(self.comm)
            child.gathered.record_stream(self.comm)
            self.group.all_gather_into_tensor(child.gathered, wire.contiguous())
            child.ready = self._event(child, "moe_gather_ready")
            child.ready.record(self.comm)
        child.wire = None

    def _moe(self, layer, child, *, defer_scatter=False, compact=False):
        from sglang.srt.models.deepseek_v4 import _every_row_routed

        compute = torch.cuda.current_stream()
        compute.wait_event(child.ready)
        child.gathered.record_stream(compute)
        with get_forward().scoped(mlp_reduce_scatter=True), _every_row_routed(
            child.batch, child.gathered.shape[0]
        ):
            if child.packet_layout is not None:
                from sglang.srt.layers.moe.cuda_cp_prepared_moe import (
                    execute_prepared,
                    unpack_packet,
                )

                prepared, topk = unpack_packet(
                    child.gathered,
                    child.packet_layout,
                    workspace=lambda name, shape, dtype: self._buffer(
                        child, name, shape, child.gathered, dtype
                    ),
                )
                output = execute_prepared(layer.mlp, prepared, topk)
            else:
                output = layer.mlp(
                    child.gathered,
                    child.batch,
                    input_ids=child.ids,
                    input_ids_global=child.global_ids,
                    return_moe_output=False,
                )
        if not isinstance(output, torch.Tensor) or output.ndim != 2:
            raise RuntimeError("CUDA CP-TBO requires finalized token-major MoE output")
        if compact:
            output = self._select_replay_scatter(child, output)
        workspace = getattr(child, "comm_workspace", None)
        child.output = (
            workspace.reduce_scatter_output(output, self.size)
            if workspace is not None
            else self._buffer(child, "moe_output",
                              (output.shape[0] // self.size, output.shape[1]), output)
        )
        child.partial = output
        child.expert_ready = self._event(child, "expert_ready")
        child.expert_ready.record(compute)
        child.local = child.gathered = None
        if not defer_scatter:
            self._start_moe_scatter(child)

    def _start_moe_scatter(self, child):
        output = child.partial
        if output.shape[0] == 0:
            child.ready = self._event(child, "moe_scatter_ready")
            child.ready.record(torch.cuda.current_stream())
            child.partial = None
            return
        with torch.cuda.stream(self.comm):
            self.comm.wait_event(child.expert_ready)
            output.record_stream(self.comm)
            child.output.record_stream(self.comm)
            self.group.reduce_scatter_tensor(child.output, output.contiguous())
            child.ready = self._event(child, "moe_scatter_ready")
            child.ready.record(self.comm)
        child.partial = None

    def _finish(self, layer, child):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        compute = torch.cuda.current_stream()
        compute.wait_event(child.ready)
        child.output.record_stream(compute)
        if child.output.shape[0] == 0:
            pre = (child.ffn_stats[0] if child.ffn_stats is not None
                   else child.ffn_residual.new_empty((0, child.ffn_residual.shape[1])))
            child.state = mhc.HcState(child.ffn_residual, pre=pre)
            child.output = child.ffn_residual = child.ffn_stats = None
            return
        child.state = mhc.run_moe_post(
            layer.ffn_hc,
            child.output,
            child.ffn_residual,
            stats_stream=None,
            next=None,
            world_size=layer.mlp.tp_size,
            precomputed=child.ffn_stats,
        )
        child.output = child.ffn_residual = child.ffn_stats = None

    def _plan_replay_handoff(self, children, batch, tail):
        from sglang.srt.models.deepseek_v41_replay_compact import plan_tail_selection

        if tail.cp_metadata is None:
            raise RuntimeError("Compact CP replay requires the parent tail CP layout")
        for child in children:
            plan = plan_tail_selection(
                batch.extend_seq_lens_cpu, tail.extend_seq_lens_cpu,
                child.batch.tbo_parent_token_range, self.size, self.rank,
                child.state.residual.shape[0],
            )
            for name in ("local_indices", "real_local_indices", "rs_indices"):
                plan[name + "_gpu"] = _device(plan[name], torch.long, child.ids.device)
            child.replay_selection = plan
        if sum(child.replay_selection["real_rows"] for child in children) != tail.token_indices.numel():
            raise RuntimeError("Compact replay selection disagrees with parent ownership")

    def _select_replay_scatter(self, child, output):
        selection = child.replay_selection
        output = output.index_select(0, selection["rs_indices_gpu"])
        indices = selection["local_indices_gpu"]
        child.ffn_residual = child.ffn_residual.index_select(0, indices)
        if child.ffn_stats is not None:
            child.ffn_stats = tuple(value.index_select(0, indices) for value in child.ffn_stats)
        return output

    @staticmethod
    def _join_replay_rows(parts, pad_rows):
        rows = torch.cat(parts)
        if pad_rows:
            rows = torch.cat([rows, rows.new_zeros((pad_rows, *rows.shape[1:]))])
        return rows

    def _publish_compact_replay(self, backend, children, batch, tail):
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

        target_metadata = backend.tail_forward_metadata
        target_core = target_metadata.core_attn_metadata
        offset = 0
        publications = []
        for child in children:
            selection = child.replay_selection
            count = selection["real_rows"]
            indices = selection["real_local_indices_gpu"]
            metadata = child.context.attn_backend.forward_metadata
            core = metadata.core_attn_metadata
            for ratio in target_core.low_ratios:
                for getter in ("sparse_page_indices", "sparse_raw_indices", "sparse_topk_lengths"):
                    source = getattr(core, getter)(ratio)
                    target = getattr(target_core, getter)(ratio)
                    if (source is None) != (target is None):
                        raise RuntimeError("Compact replay sparse metadata is incomplete")
                    if source is not None:
                        target[offset : offset + count].copy_(source.index_select(0, indices))
            offset += count
            publications.append(metadata.candidate_metadata)
        present = [publication is not None for publication in publications]
        if any(present) and not all(present):
            raise RuntimeError("Compact replay needs candidate metadata for both children")
        if all(present):
            if not all(isinstance(publication, BlockIds) for publication in publications):
                raise RuntimeError("CUDA CP-TBO compact replay requires dense candidate block ids")
            width = max(publication.blocks.shape[1] for publication in publications)
            pieces = [[] for _ in range(batch.batch_size)]
            for child, publication in zip(children, publications, strict=True):
                if publication.rows_per_request is None:
                    raise RuntimeError("Compact replay candidate rows lack request geometry")
                starts = list(accumulate(publication.rows_per_request, initial=0))
                for request, child_request, start, count in child.replay_selection["mask_slices"]:
                    if count:
                        rows = publication.blocks[starts[child_request] + start : starts[child_request] + start + count]
                        if rows.shape[0] != count:
                            raise RuntimeError("Compact replay candidate rows are incomplete")
                        pieces[request].append(torch.nn.functional.pad(
                            rows, (0, width - rows.shape[1]), value=-1))
            blocks = []
            for request, request_pieces in enumerate(pieces):
                rows = (torch.cat(request_pieces) if request_pieces
                        else publications[0].blocks.new_empty((0, width)))
                if rows.shape[0] != tail.local_lens_cpu[request]:
                    raise RuntimeError("Compact replay candidate ownership differs from the parent")
                blocks.append(rows)
            target_metadata.candidate_metadata = BlockIds(
                blocks=torch.cat(blocks), rows_per_request=tail.local_lens_cpu,
            )
        else:
            target_metadata.candidate_metadata = None
        backend.cuda_cp_tbo_tail_metadata_ready = True

    def run_layers(self, model, state, batch, hashes, end_layer, capture_dspark, aux, *, tail=None):
        from sglang.srt.models import deepseek_v4_mhc as mhc

        backend = get_attn_backend()
        backend.cuda_cp_tbo_tail_metadata_ready = False
        children = self._states(model, batch, state, hashes)
        if len(children) != 2:
            raise RuntimeError("CUDA CP-TBO requires two CP-aligned child ranges")
        if getattr(model, "tail_writes_source_kv", False):
            tail = None
        captures = [[], []]
        compact_published = False
        try:
            if tail is not None:
                backend.cuda_cp_tbo_tail_metadata_ready = False
                self._plan_replay_handoff(children, batch, tail)
            for slot, child in enumerate(children):
                child.slot = slot
                self._prefetch_engram(model.layers[model.start_layer], child)
            for child, child_aux in zip(children, captures, strict=True):
                with forward_context(child.context):
                    self._prepare_attention(
                        model,
                        model.layers[model.start_layer],
                        child,
                        capture_dspark,
                        child_aux,
                    )
            for child, child_aux in zip(children, captures, strict=True):
                with forward_context(child.context):
                    self._attention(
                        model,
                        model.layers[model.start_layer],
                        child,
                        capture_dspark,
                        child_aux,
                        defer_gather=True,
                    )
            for child in children:
                self._start_moe_gather(child)
            for i in range(model.start_layer, end_layer):
                layer = model.layers[i]
                first, second = children
                with forward_context(first.context):
                    self._moe(layer, first, **({"compact": True} if tail is not None and i + 1 == end_layer else {}))
                    if i + 1 < end_layer:
                        self._prefetch_engram(model.layers[i + 1], first, first.ready)
                with forward_context(second.context):
                    self._moe(layer, second, defer_scatter=True,
                              **({"compact": True} if tail is not None and i + 1 == end_layer else {}))
                with forward_context(first.context):
                    self._finish(layer, first)
                    if i + 1 < end_layer:
                        self._prepare_attention(
                            model,
                            model.layers[i + 1],
                            first,
                            capture_dspark,
                            captures[0],
                        )
                self._start_moe_scatter(second)
                if i + 1 < end_layer:
                    self._prefetch_engram(model.layers[i + 1], second, second.ready)
                with forward_context(second.context):
                    self._finish(layer, second)
                    if i + 1 < end_layer:
                        self._prepare_attention(
                            model,
                            model.layers[i + 1],
                            second,
                            capture_dspark,
                            captures[1],
                        )
                if i + 1 < end_layer:
                    for child, child_aux in zip(children, captures, strict=True):
                        with forward_context(child.context):
                            self._attention(
                                model,
                                model.layers[i + 1],
                                child,
                                capture_dspark,
                                child_aux,
                                defer_gather=True,
                            )
                    for child in children:
                        self._start_moe_gather(child)
            for entries in zip(*captures):
                if tail is None:
                    aux.append(torch.cat(entries))
                else:
                    aux.append(self._join_replay_rows([
                        rows.index_select(0, child.replay_selection["real_local_indices_gpu"])
                        for child, rows in zip(children, entries, strict=True)
                    ], tail.pad_rows))
            states = [
                child.state.materialized(model.layers[end_layer - 1].hc_cfg)
                for child in children
            ]
            if tail is not None:
                self._publish_compact_replay(backend, children, batch, tail)
                def join(name):
                    return self._join_replay_rows([
                        getattr(s, name)[:child.replay_selection["real_rows"]]
                        for s, child in zip(states, children, strict=True)
                    ], tail.pad_rows)
                result = CPTBOReplayResult(mhc.HcState(join("residual"), join("pre")), tail)
                compact_published = True
                return result
            return mhc.HcState(
                torch.cat([s.residual for s in states]),
                torch.cat([s.pre for s in states]),
            )
        except BaseException:
            if tail is not None:
                backend.cuda_cp_tbo_tail_metadata_ready = False
            raise
        finally:
            if not compact_published:
                backend.cuda_cp_tbo_tail_metadata_ready = False
            try:
                torch.cuda.current_stream().wait_stream(self.comm)
                window = backend.token_to_kv_pool.request_window
                if window is not None:
                    window.activate(
                        backend.forward_metadata.core_attn_metadata.request_window_layout
                    )
            except BaseException:
                backend.cuda_cp_tbo_tail_metadata_ready = False
                raise
