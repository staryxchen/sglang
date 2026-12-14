"""The compact decoder-tail boundary for DSpark prefill under interleave CP."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.logits_processor import LogitsMetadata

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def prepare_dspark_cp_tail_output(forward_batch: ForwardBatch, tail):
    """Describe compact output without changing the full request/KV layout.

    The model restores full CP metadata after its late layers, but DSpark keeps
    its target and auxiliary hidden states compact. Gather those states using
    the tail's original rank ownership; use full-extend indices for KV injection.
    """
    if tail is None or tail.cp_metadata is None:
        raise RuntimeError("DSpark bounded CP output requires tail CP metadata")

    token_indices = tail.global_token_indices
    if token_indices is None:
        raise RuntimeError("DSpark CP output requires precomputed global tail indices")
    if (
        token_indices.ndim != 1
        or token_indices.dtype != torch.int64
        or token_indices.device != forward_batch.input_ids.device
    ):
        raise RuntimeError("DSpark CP output global tail indices have an invalid layout")
    tail_lens_cpu = tail.extend_seq_lens_cpu
    tail_len = max(tail_lens_cpu, default=0)
    if tail_lens_cpu != [min(n, tail_len) for n in forward_batch.extend_seq_lens_cpu]:
        raise RuntimeError("DSpark CP output tail lengths differ from attention")
    if (
        token_indices.numel() != sum(tail_lens_cpu)
        or token_indices.numel() != tail.cp_metadata.total_seq_lens
    ):
        raise RuntimeError("DSpark CP output tail length differs from CP metadata")
    gather_batch = replace(forward_batch, attn_cp_metadata=tail.cp_metadata)

    input_ids = forward_batch.input_ids.index_select(0, token_indices)
    logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
    logits_metadata.extend_seq_lens = tail.extend_seq_lens
    logits_metadata.extend_seq_lens_cpu = tail_lens_cpu
    logits_metadata.extend_logprob_start_lens_cpu = tail_lens_cpu
    return gather_batch, input_ids, logits_metadata, token_indices
