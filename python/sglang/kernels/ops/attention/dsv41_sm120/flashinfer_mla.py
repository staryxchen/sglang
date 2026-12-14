"""FlashInfer 0.7.1 dual-partition sparse MLA for DeepSeek-V4.1 extends.

The 512 selected keys are split into two 256-key partitions that FlashInfer
attends in one call (BF16 QK, FP8 PV). The packed 584-byte DSv4 cache pages
touched by the indices are converted to FlashInfer's 64-token page layout on
every call, so no converted KV survives between calls.

The sixteen static query/page families are already operator-qualified.
Additionally, 4096 < Q <= 8192, aligned to 64, is admitted only after an explicit
untimed real-input qualification phase passes the vendor's 0.97 output and LSE
cosine guard against H32. Ordinary live calls never initiate qualification:
unknown large families retain H32. Qualification consumes FlashInfer and compares
an H32 shadow on CPU in bounded FP64 chunks, outside CUDA graph capture.
This is operator admission, not a claim of byte equality or model accuracy.
"""

import math

import torch
from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention

from sglang.kernels.ops.attention.dsv41_sm120.forward_context import (
    current_forward_info,
)
from sglang.kernels.ops.attention.flash_mla_sm120 import _split_kv_pages_to_64

_TOPK = 512
_PARTITION = 256
_PAGE_SIZES = (128, 256)
# Extend lengths (queries per call) at which this route matched the
# tensor-core kernel at cosine >= 0.97.
_QUERY_COUNTS = (512, 640, 736, 832, 928, 1024, 2048, 4096)
_PACKED_TOKEN_BYTES = 584
_MIN_COSINE = 0.97
_COMPARISON_CHUNK = 1 << 20
_qualified_families = set()
_checked_shadow_shapes = set()


def flashinfer_eligible(queries: int, topk: int, page_size: int) -> bool:
    return queries in _QUERY_COUNTS and topk == _TOPK and page_size in _PAGE_SIZES


def _family(v):
    return (v["O_ptr"].shape[0], v["topk"], v["page_size"])


def _geometry(v):
    return (
        str(v["O_ptr"].device),
        v["O_ptr"].shape[0],
        v["topk"],
        v["page_size"],
        v["page_bytes"],
        v["has_topk_len"],
        tuple(v["Q_ptr"].stride()),
        tuple(v["indices_ptr"].stride()),
    )


def _bounded_family(v) -> bool:
    queries = v["O_ptr"].shape[0]
    if not (
        4096 < queries <= 8192
        and queries % 64 == 0
        and v["topk"] == _TOPK
        and v["page_size"] in _PAGE_SIZES
    ):
        return False
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return (
        parallel.pp_group.world_size == 1
        and parallel.tp_group.world_size == 8
        and parallel.attn_cp_size == 8
        and parallel.moe_ep_size == 8
    )


def _qualification_active() -> bool:
    info = current_forward_info()
    return (
        info is not None
        and info.capture_isl is not None
        and not torch.cuda.is_current_stream_capturing()
    )


def flashinfer_admitted(v) -> bool:
    """Static admission, or a bounded family qualified on real inputs."""
    return flashinfer_eligible(*_family(v)) or (
        _bounded_family(v)
        and (_family(v) in _qualified_families or _qualification_active())
    )


def flashinfer_needs_qualification(v) -> bool:
    return (
        _qualification_active()
        and (current_forward_info().epoch, _geometry(v)) not in _checked_shadow_shapes
    )


def qualify_flashinfer(v, reference_out, reference_lse) -> None:
    """Check every real-input element with chunked FP64 precision metrics."""
    for index, (actual, reference) in enumerate(
        ((v["O_ptr"], reference_out), (v["LSE_ptr"], reference_lse))
    ):
        actual, reference = actual.detach().cpu(), reference.detach().cpu()
        if index == 0:
            assert torch.isfinite(actual).all().item()
            assert torch.isfinite(reference).all().item()
        assert not torch.isnan(actual).any().item()
        assert not torch.isnan(reference).any().item()
        if torch.equal(actual.view(torch.uint8), reference.view(torch.uint8)):
            continue
        xx_parts, yy_parts, dot_parts = [], [], []
        flat_a, flat_b = actual.reshape(-1), reference.reshape(-1)
        for lo in range(0, flat_a.numel(), _COMPARISON_CHUNK):
            aa = flat_a[lo : lo + _COMPARISON_CHUNK]
            bb = flat_b[lo : lo + _COMPARISON_CHUNK]
            fa, fb = torch.isfinite(aa), torch.isfinite(bb)
            assert torch.equal(fa, fb) and torch.equal(aa[~fa], bb[~fb])
            x = torch.where(fa, aa, 0.0).double()
            y = torch.where(fb, bb, 0.0).double()
            xx_parts.append(torch.dot(x, x).item())
            yy_parts.append(torch.dot(y, y).item())
            dot_parts.append(torch.dot(x, y).item())
        xx, yy, dot = math.fsum(xx_parts), math.fsum(yy_parts), math.fsum(dot_parts)
        if xx == yy == 0:
            cosine = 1.0
        elif xx == 0 or yy == 0:
            cosine = 0.0
        else:
            cosine = max(-1.0, min(1.0, dot / math.sqrt(xx) / math.sqrt(yy)))
        assert math.isfinite(cosine) and cosine >= _MIN_COSINE, (
            "FlashInfer shadow cosine",
            _geometry(v),
            index,
            cosine,
        )
    if not flashinfer_eligible(*_family(v)):
        _qualified_families.add(_family(v))
    _checked_shadow_shapes.add((current_forward_info().epoch, _geometry(v)))


def flashinfer_sparse_mla(
    q: torch.Tensor,
    cache_uint8: torch.Tensor,
    indices: torch.Tensor,
    topk_length,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    sm_scale: float,
    page_size: int,
    page_bytes: int,
) -> None:
    """Writes ``out`` ``[queries, 64, 512]`` and ``lse`` ``[queries, 64]``."""
    assert out.is_contiguous() and lse.is_contiguous()
    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert cache_uint8.dtype == torch.uint8 and cache_uint8.stride() == (1,)
    assert cache_uint8.numel() % page_bytes == 0
    cache = cache_uint8.as_strided(
        (cache_uint8.numel() // page_bytes, page_size, 1, _PACKED_TOKEN_BYTES),
        (page_bytes, _PACKED_TOKEN_BYTES, _PACKED_TOKEN_BYTES, 1),
    )
    split = _split_kv_pages_to_64(cache, page_size, touched_indices=indices)
    first = indices[:, :_PARTITION].contiguous()
    second = indices[:, _PARTITION:].contiguous()
    if topk_length is not None:
        first_length = topk_length.clamp(min=0, max=_PARTITION)
        second_length = (topk_length - _PARTITION).clamp(min=0, max=_PARTITION)
    else:
        first_length = second_length = None
    _sparse_mla_sm120_paged_attention(
        q,
        split,
        first,
        out,
        lse,
        sm_scale,
        topk_length=first_length,
        attn_sink=None,
        extra_kv_cache=split,
        extra_indices=second,
        extra_topk_length=second_length,
        mid_out=None,
        mid_lse=None,
        lse_scale=math.log(2),
        prefill_impl="mg",
    )
