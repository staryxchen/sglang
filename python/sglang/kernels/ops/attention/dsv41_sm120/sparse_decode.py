"""DeepSeek-V4.1 SM120 sparse-MLA routing (``SGLANG_DSV41_SM120_ATTN_ROUTING``).

Replaces every launch of ``_tiled_sparse_decode_kernel``. Extends with more
than 64 queries and the DeepSeek-V4.1 geometry (64 heads, 448 NoPE + 64 RoPE)
use FlashInfer dual-partition for its validated shapes, otherwise the
32-head tensor-core kernel. Bounded large families require an explicit
untimed real-input qualification phase. Routing depends on the current
input geometry, not the requests' prefix-cache hit history.

Everything else (decode, short extends) uses the eight-head shared-tile Gluon
kernel. The arguments are those of ``_tiled_sparse_decode_kernel``.
"""

import torch
import triton

from sglang.kernels.ops.attention.dsv41_sm120.flashinfer_mla import (
    flashinfer_admitted,
    flashinfer_needs_qualification,
    flashinfer_sparse_mla,
    qualify_flashinfer,
)
from sglang.kernels.ops.attention.dsv41_sm120.forward_context import (
    current_forward_info,
)
from sglang.kernels.ops.attention.dsv41_sm120.register_heads import (
    _register_heads_kernel,
)
from sglang.kernels.ops.attention.dsv41_sm120.tensorcore_mla import (
    _sm120_mla_tensorcore_matched_kernel,
)

# Positional parameters of ``_tiled_sparse_decode_kernel`` (before NOPE_PAD).
_ARG_NAMES = (
    "Q_ptr",
    "cache_fp8_ptr",
    "cache_uint8_ptr",
    "cache_bf16_ptr",
    "indices_ptr",
    "topk_len_ptr",
    "O_ptr",
    "LSE_ptr",
    "sm_scale",
    "page_size",
    "page_bytes",
    "scale_section_off",
    "H",
    "topk",
    "topk_rounded",
    "has_topk_len",
    "stride_qb",
    "stride_qh",
    "stride_ob",
    "stride_oh",
    "stride_ib",
)

_HEADS = 64
_MIN_EXTEND_QUERIES = 65
# Tensor-core tile when FlashInfer has no validated shape.
_HEAD_TILE = dict(HM=32, TN=32, num_warps=8, num_stages=1)
_REGISTER_HEADS_PER_CTA = 8


def _is_long_extend(v) -> bool:
    info = current_forward_info()
    out, lse = v["O_ptr"], v["LSE_ptr"]
    return (
        info is not None
        and info.is_extend
        and out.shape[0] >= _MIN_EXTEND_QUERIES
        and v["H"] == _HEADS
        and v["NOPE_PAD"] == 512
        and v["ROPE_DIM"] == 64
        and v["NOPE_DIM_RT"] == 448
        and v["scale_section_off"] == v["page_size"] * 576
        and out.is_contiguous()
        and lse.is_contiguous()
        and v["Q_ptr"].dtype == torch.bfloat16
    )


def _run_tensorcore(grid, v) -> None:
    fp8, packed, bf16 = v["cache_fp8_ptr"], v["cache_uint8_ptr"], v["cache_bf16_ptr"]
    indices, lengths, q = v["indices_ptr"], v["topk_len_ptr"], v["Q_ptr"]
    # The second partition and the sink are disabled; their pointers are unused.
    _sm120_mla_tensorcore_matched_kernel[
        (grid[0], triton.cdiv(v["H"], _HEAD_TILE["HM"]))
    ](
        q,
        fp8,
        packed,
        bf16,
        indices,
        lengths,
        fp8,
        packed,
        bf16,
        indices,
        lengths,
        q,
        v["O_ptr"],
        v["LSE_ptr"],
        SCALE=v["sm_scale"],
        HEADS=v["H"],
        SQB=v["stride_qb"],
        SQH=v["stride_qh"],
        SI1=v["stride_ib"],
        SI2=v["stride_ib"],
        PBS1=v["page_size"],
        PAGE1=v["page_bytes"],
        PBS2=v["page_size"],
        PAGE2=v["page_bytes"],
        TOP1=v["topk"],
        TOP2=0,
        HAS_L1=v["has_topk_len"],
        HAS_L2=False,
        HAS_EXTRA=False,
        HAS_SINK=False,
        **_HEAD_TILE,
    )


def _run_flashinfer(v) -> None:
    flashinfer_sparse_mla(
        v["Q_ptr"],
        v["cache_uint8_ptr"],
        v["indices_ptr"],
        v["topk_len_ptr"] if v["has_topk_len"] else None,
        v["O_ptr"],
        v["LSE_ptr"],
        sm_scale=v["sm_scale"],
        page_size=v["page_size"],
        page_bytes=v["page_bytes"],
    )


def dsv41_sm120_sparse_decode(grid, args, kwargs) -> None:
    """Drop-in for ``_tiled_sparse_decode_kernel[grid](*args, **kwargs)``."""
    assert len(args) == len(_ARG_NAMES)
    v = dict(zip(_ARG_NAMES, args))
    v.update(kwargs)
    if not _is_long_extend(v):
        _register_heads_kernel[(grid[0], grid[1] // _REGISTER_HEADS_PER_CTA)](
            *args,
            **kwargs,
            BLOCK_T=16,
            GH=_REGISTER_HEADS_PER_CTA,
            num_warps=4,
            num_stages=2,
            num_ctas=1,
        )
    elif flashinfer_admitted(v):
        _run_flashinfer(v)
        if flashinfer_needs_qualification(v):
            # Qualification consumes FlashInfer, matching the vendor capture
            # phase, and checks an unconsumed H32 shadow on identical inputs.
            reference = dict(v)
            reference["O_ptr"] = torch.empty_like(v["O_ptr"])
            reference["LSE_ptr"] = torch.empty_like(v["LSE_ptr"])
            _run_tensorcore(grid, reference)
            qualify_flashinfer(v, reference["O_ptr"], reference["LSE_ptr"])
    else:
        _run_tensorcore(grid, v)
