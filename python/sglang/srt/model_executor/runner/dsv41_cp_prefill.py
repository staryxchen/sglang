# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Native NVIDIA CP8 boundary optimizations, selected by structural eligibility.

The vocabulary path ports NVIDIA's embedding_cp_rs_runtime_v113.py: preserve
native vocabulary masking and lookup, but reduce directly into interleaved CP
rows. Unsupported models, topologies, and consumers keep the normal runner
path. No runtime installation or reference forward is needed.

The output path ports NVIDIA's compact_cp_logits_v019.py in two stages: omit
unused prehead states, then exchange only each request's final normalized row
when logits have no other row consumers. BF16 payloads travel as integer words,
not floating-point reductions. Compact logits metadata stays local to the call;
the scheduler batch and DSPARK full-extend hidden-row mapping are untouched.
"""

import logging
from dataclasses import replace
from itertools import accumulate

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.layers.cp.padding import pad_local_rows
from sglang.srt.layers.cp.utils import cp_gather_after_forward
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.logits_processor import LogitsMetadata
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.async_probe import maybe_detect_oob


def _is_dsv41_tp8_cp8(model, batch):
    if getattr(getattr(model, "config", None), "model_type", None) != "deepseek_v41":
        return False
    parallel = get_parallel()
    return (
        parallel.world_group.world_size == parallel.attn_cp_size == 8
        and parallel.tp_group.world_size == 8
        and parallel.pp_group.world_size == parallel.attn_dp_size == 1
        and parallel.tp_group.ranks == parallel.attn_cp_group.ranks
        and parallel.tp_group.rank_in_group == parallel.attn_cp_rank
        and isinstance(batch.attn_cp_metadata, InterleaveContextParallelMetadata)
    )


def _cp_embedding_table_indices(embed, ids):
    """Map global IDs to concatenated padded TP shards, including added vocab."""
    if not embed.num_added_embeddings:
        return ids
    org_per_rank = embed.org_vocab_size_padded // embed.tp_size
    partition = embed.num_embeddings_per_partition
    original = (ids // org_per_rank) * partition + ids % org_per_rank
    added_per_rank = (
        embed.num_embeddings_padded - embed.org_vocab_size_padded
    ) // embed.tp_size
    added = (ids - embed.org_vocab_size).clamp_min(0)
    mapped_added = (
        (added // added_per_rank) * partition + org_per_rank + added % added_per_rank
    )
    return torch.where(ids < embed.org_vocab_size, original, mapped_added)


def _cp_embedding_full_table(embed, group):
    """Gather immutable BF16 shards once; never refresh on a rank-local decision.

    The ordinary weight_loader clears this cache on all ranks. Unsupported
    out-of-band weight replacement must restart/reload rather than use stale rows.
    """
    weight = embed.weight
    try:
        version = weight._version
    except RuntimeError:  # Inference tensors do not expose a version counter.
        version = None
    stamp = (
        weight.data_ptr(),
        tuple(weight.shape),
        weight.dtype,
        weight.device,
        version,
    )
    cached = getattr(embed, "_cp_prefill_full_embedding_cache", None)
    if cached is not None:
        source, previous, table, ready = cached
        if source is not weight or previous != stamp:
            raise RuntimeError(
                "CP embedding weight changed; reload all ranks or restart before reuse"
            )
        torch.cuda.current_stream().wait_event(ready)
        return table
    with torch.profiler.record_function("cp_embedding/all_gather_weights_once"):
        table = weight.new_empty((weight.shape[0] * embed.tp_size, weight.shape[1]))
        group.all_gather_into_tensor(table, weight.contiguous())
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
    embed._cp_prefill_full_embedding_cache = (weight, stamp, table, ready)
    if group.rank_in_group == 0:
        logging.getLogger(__name__).info(
            "CP embedding full vocabulary cached: %s bytes extra per rank; decode unchanged",
            table.numel() * table.element_size(),
        )
    return table


def _cp_embedding_layout_supported(metadata, cp_size, input_rows):
    """Require the ordinary interleave layout before entering a collective.

    This checks host metadata only, never synchronizes GPU tensors. Custom tail
    mappings and malformed layouts stay on the original runner path. All ranks
    must receive the same batch metadata and mode, as for the original path.
    """
    total = int(metadata.total_seq_lens)
    if total <= 0 or total > input_rows:
        return False
    if any(
        getattr(metadata, name, None) is not None
        for name in ("gather_index", "local_index")
    ):
        return False
    logical = getattr(metadata, "per_rank_logical_token", None)
    physical = getattr(metadata, "per_rank_actual_token", None)
    expected = [
        total // cp_size + int(rank < total % cp_size) for rank in range(cp_size)
    ]
    if not isinstance(physical, (list, tuple)) or len(physical) != cp_size:
        return False
    if any(type(n) is not int or n < expected[0] for n in physical):
        return False
    if len(set(physical)) != 1 or input_rows > sum(physical):
        return False
    if logical is None:
        if total % cp_size or list(physical) != expected:
            return False
    elif not isinstance(logical, (list, tuple)) or list(logical) != expected:
        return False
    maximum = getattr(metadata, "max_rank_len", None)
    return maximum is None or (
        isinstance(maximum, (list, tuple)) and list(maximum) == list(physical)
    )


def try_cp_embedding_reduce_scatter(model, batch):
    """Return CP-local embeddings, or None to retain embedding + CP shard.

    Each token has one vocabulary owner, so reduce-scatter sums the same masked
    contributions as the original all-reduce. The opt-in all_gather mode caches
    the BF16 vocabulary once and then looks up only this rank's token IDs.
    Explicit modes are pure-text EXTEND only; default auto is unchanged.
    Ragged interleave rows are zeroed
    before applying the model's ordinary physical-row padding. Runner padding
    IDs are still checked, even when they lie beyond the logical token count.
    """
    mode = envs.SGLANG_DSV41_CP_EMBEDDING_MODE.get()
    if mode not in ("auto", "all_reduce", "reduce_scatter", "all_gather"):
        raise ValueError(f"Invalid SGLANG_DSV41_CP_EMBEDDING_MODE={mode!r}")
    if mode == "all_reduce":
        return None
    if (
        (mode == "auto" and getattr(model, "capture_aux_hidden_states", False))
        or batch.spec_info is not None
        or batch.contains_mm_inputs()
    ):
        return None
    if mode != "auto":
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        if batch.forward_mode != ForwardMode.EXTEND:
            return None
    if mode != "auto" and (
        torch.compiler.is_compiling()
        or torch.cuda.is_current_stream_capturing()
        or any(value is not None for value in (getattr(batch, "lora_ids", None) or []))
    ):
        return None
    if not _is_dsv41_tp8_cp8(model, batch):
        return None
    metadata = batch.attn_cp_metadata
    if mode != "auto" and not _cp_embedding_layout_supported(
        metadata, get_parallel().attn_cp_size, batch.input_ids.numel()
    ):
        return None
    total = int(metadata.total_seq_lens)
    if (
        not model.pp_group.is_first_rank
        or total <= 0
        or (metadata.per_rank_logical_token is None and total % 8 != 0)
        or get_attn_tp_context().input_scattered
    ):
        return None
    embed = model.get_input_embeddings()
    if (
        embed.tp_size != 8
        or embed.use_attn_tp_group
        or embed.embedding_dim != 5120
        or (embed.output_dtype or embed.weight.dtype) != torch.bfloat16
    ):
        return None

    input_ids = batch.input_ids
    assert input_ids.ndim == 1 and total <= input_ids.numel()
    maybe_detect_oob(
        input_ids, 0, embed.num_embeddings, "VocabParallelEmbedding input id"
    )
    parallel = get_parallel()
    cp_size = parallel.attn_cp_size
    rank = parallel.attn_cp_rank
    rows = (total + cp_size - 1) // cp_size
    if mode == "all_gather":
        from sglang.srt.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
            VocabParallelEmbedding,
        )

        if (
            type(embed) is not VocabParallelEmbedding
            or type(embed.quant_method) is not UnquantizedEmbeddingMethod
            or embed.weight.dtype != torch.bfloat16
            or not embed.weight.is_cuda
            or not embed.weight.is_contiguous()
            or embed.weight.shape != (embed.num_embeddings_per_partition, 5120)
        ):
            return None
        with torch.profiler.record_function("cp_embedding/all_gather_cached_lookup"):
            table = _cp_embedding_full_table(embed, parallel.tp_group)
            ids = input_ids[:total][rank::cp_size].long()
            if ids.numel() < rows:
                ids = torch.cat((ids, ids.new_zeros(rows - ids.numel())))
            invalid = (ids < 0) | (ids >= embed.num_embeddings)
            safe_ids = ids.masked_fill(invalid, 0)
            indices = _cp_embedding_table_indices(embed, safe_ids)
            output = torch.index_select(table, 0, indices)
            output.masked_fill_(invalid.unsqueeze(-1), 0)
    else:
        with torch.profiler.record_function("cp_embedding/reduce_scatter"):
            ids = input_ids[:total]
            if total < rows * cp_size:
                ids = torch.cat((ids, ids.new_zeros(rows * cp_size - total)))
            # RS returns contiguous rank-major chunks. Pack the original
            # interleave indices first: packed[r * rows + k] = ids[r + k * CP].
            # Reordering the lookup rows is not a second CP split in the runner.
            ids = ids.view(rows, cp_size).transpose(0, 1).contiguous().view(-1)
            partial = embed._embed_local_shard(ids)
            assert partial.shape == (rows * cp_size, 5120)
            assert partial.dtype == torch.bfloat16
            output = partial.new_empty((rows, partial.shape[1]))
            parallel.tp_group.reduce_scatter_tensor(output, partial)
    live = total // cp_size + int(rank < total % cp_size)
    if live < rows:
        output[live:].zero_()
    output = pad_local_rows(output, metadata, dim=0)
    assert output.shape[0] == metadata.per_rank_actual_token[rank]
    return output


@triton.jit(do_not_specialize=["N", "PHYSICAL"])
def _pack_last_norm_rows(
    X,
    INDEX,
    MAP,
    OUT,
    N,
    STRIDE: tl.constexpr,
    PHYSICAL,
    RANK: tl.constexpr,
    HAS_MAP: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    logical = tl.load(INDEX + row)
    if HAS_MAP:
        packed = tl.load(MAP + logical)
        owner = packed // PHYSICAL
        local = packed % PHYSICAL
    else:
        owner = logical % 8
        local = logical // 8
    bits = tl.load(
        X + local * STRIDE + col,
        (owner == RANK) & (local < N) & (col < 5120),
        other=0,
    )
    tl.store(OUT + row * 5120 + col, bits, col < 5120)


def gather_cp_logits_inputs(model, batch, hidden_states, input_ids, stream):
    """Gather normal CP output, or elide unused prehead / normalized rows.

    Call only with the original batch, never DSPARK's compact-tail metadata.
    Hidden and auxiliary consumers retain both full tensors. Input-logprob,
    pooling, delimiter, speculative and prefill-only consumers may skip unused
    prehead states but retain all normalized rows and original metadata.
    """
    if (
        not _is_dsv41_tp8_cp8(model, batch)
        or not model.pp_group.is_last_rank
        or batch.capture_hidden_mode.need_capture()
        or getattr(model, "capture_aux_hidden_states", False)
        or batch.contains_mm_inputs()
        or not isinstance(hidden_states, tuple)
        or len(hidden_states) != 2
    ):
        return cp_gather_after_forward(hidden_states, batch, stream), input_ids, batch

    norm, prehead = hidden_states
    if not (
        isinstance(norm, torch.Tensor)
        and isinstance(prehead, torch.Tensor)
        and norm.ndim == prehead.ndim == 2
        and norm.shape[1] == 5120
        and prehead.shape == (norm.shape[0], 20480)
    ):
        return cp_gather_after_forward(hidden_states, batch, stream), input_ids, batch

    metadata = LogitsMetadata.from_forward_batch(batch)
    lengths = metadata.extend_seq_lens_cpu
    compact = (
        not metadata.extend_return_logprob
        and not layernorm_sp.runs_sp(metadata.forward_mode)
        and not metadata.is_prefill_only
        and metadata.draft_extend_select_index is None
        and batch.spec_info is None
        and batch.multi_item_delimiter_indices is None
        and batch.token_indices_to_pool is None
        and metadata.forward_mode.is_extend()
        and lengths is not None
        and len(lengths) > 0
        and min(lengths) > 0
        and norm.dtype == torch.bfloat16
        and norm.is_cuda
        and norm.stride(1) == 1
    )
    if not compact:
        return (cp_gather_after_forward(norm, batch, stream), None), input_ids, batch

    cp_metadata = batch.attn_cp_metadata
    parallel = get_parallel()
    logical_lengths = (
        cp_metadata.per_rank_logical_token or cp_metadata.per_rank_actual_token
    )
    # Missing owned rows must fail, not become zero payloads in the pack kernel.
    assert norm.shape[0] >= logical_lengths[parallel.attn_cp_rank]
    assert sum(lengths) <= cp_metadata.total_seq_lens <= input_ids.numel()
    last = [end - 1 for end in accumulate(lengths)]
    index = torch.tensor(last, device=norm.device, dtype=torch.int64)
    mapping = cp_metadata.gather_index
    if mapping is not None:
        assert mapping.numel() >= sum(lengths)
    physical = max(cp_metadata.per_rank_actual_token)
    output = norm.new_empty((len(last), 5120))
    _pack_last_norm_rows[(len(last), 5)](
        norm.view(torch.uint16),
        index,
        index if mapping is None else mapping,
        output.view(torch.uint16),
        norm.shape[0],
        norm.stride(0),
        physical,
        parallel.attn_cp_rank,
        mapping is not None,
        1024,
    )
    # Exactly one rank supplies each word; integer SUM preserves both BF16 bit
    # patterns, including signed zero and NaNs. Do not use a floating all-reduce
    # or GroupCoordinator's floating-point custom all-reduce dispatch here.
    dist.all_reduce(
        output.view(torch.int32),
        op=dist.ReduceOp.SUM,
        group=parallel.attn_cp_group.device_group,
    )
    compact_metadata = replace(
        metadata,
        extend_seq_lens=torch.ones_like(metadata.extend_seq_lens),
        extend_seq_lens_cpu=[1] * len(last),
        extend_logprob_start_lens_cpu=[1] * len(last),
    )
    return (output, None), input_ids.index_select(0, index), compact_metadata
