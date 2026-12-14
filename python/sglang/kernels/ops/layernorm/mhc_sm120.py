"""SM120 HC=4 decode dispatch for DeepSeek-V4.1-Flash.

SGLANG_DSV41_MHC_IMPL=sm120 enables packed statistics and the validated M<=96
launch configurations. The default, baseline, uses the original public operators.
Configure this before startup:
CUDA Graphs retain the kernels captured in their original mode.
SGLANG_DSV41_MHC_SM120_AUDIT=1 enables load and dispatch audit logs.
Unsupported shapes, layouts and devices retain the original operator semantics.
This module creates no streams or synchronization and preserves shifted pre.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.hc_combine_norm import (
    _alloc,
    _hc_combine_norm_mxfp8_kernel,
)
from sglang.kernels.ops.layernorm.hc_combine_norm import (
    hc_combine_norm as native_combine_norm,
)
from sglang.kernels.ops.layernorm.hc_combine_norm import (
    hc_combine_norm_mxfp8 as native_combine_norm_mxfp8,
)
from sglang.kernels.ops.layernorm.mhc import (
    _hc_mix_stats_partial_kernel,
)
from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn as native_stats
from sglang.kernels.ops.layernorm.mhc_post_split_h import (
    _mhc_post_split_h_kernel,
)
from sglang.kernels.ops.layernorm.mhc_post_split_h import (
    mhc_post_split_h as native_post,
)


@triton.jit
def _packed_reduce_sinkhorn_kernel(
    part_mix_ptr,
    part_sq_ptr,
    scale_ptr,
    base_ptr,
    pre_ptr,
    post_ptr,
    comb_ptr,
    m,
    inv_k,
    rms_eps,
    MIX: tl.constexpr,
    HC: tl.constexpr,
    NUM_SLICES: tl.constexpr,
    ITERS: tl.constexpr,
    EPS: tl.constexpr,
):
    """One CTA per row, unchanged physical partial layouts and slice order."""
    tl.static_assert(HC == 4 and MIX == 24)
    row = tl.program_id(0)
    if row >= m:
        return
    j = tl.arange(0, HC)
    jj = j[:, None]
    kk = j[None, :]

    # Lanes 0..23 read mix partials; lane 24 reads the separate square-sum
    # array. Lanes 25..31 are masked. This does not repack GPU memory.
    columns = tl.arange(0, 32)
    values = tl.zeros([32], dtype=tl.float32)
    for s in tl.static_range(NUM_SLICES):
        off = (s * m + row) * MIX
        pointers = tl.where(
            columns < MIX,
            part_mix_ptr + off + columns,
            part_sq_ptr + s * m + row,
        )
        values += tl.load(pointers, columns <= MIX, other=0.0)
    a_pre = tl.gather(values, j, axis=0)
    a_post = tl.gather(values, HC + j, axis=0)
    a_comb = tl.reshape(
        tl.gather(values, 2 * HC + tl.arange(0, HC * HC), axis=0),
        (HC, HC),
    )
    sq = tl.sum(tl.gather(values, tl.full((1,), MIX, tl.int32), axis=0), 0)
    rsqrt = 1.0 / tl.sqrt(sq * inv_k + rms_eps)

    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    pre = tl.sigmoid(a_pre * rsqrt * s0 + tl.load(base_ptr + j)) + EPS
    tl.store(pre_ptr + row * HC + j, pre)
    post = 2.0 * tl.sigmoid(a_post * rsqrt * s1 + tl.load(base_ptr + HC + j))
    tl.store(post_ptr + row * HC + j, post)

    comb = a_comb * rsqrt * s2 + tl.load(base_ptr + 2 * HC + jj * HC + kk)
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + EPS)
    tl.store(comb_ptr + row * HC * HC + jj * HC + kk, comb)


H, HC, K, MIX, SLICES = 5120, 4, 20480, 24, 80
POLICY_VERSION = "sm120-dspark-decode-final-20261117-v1"
_mode = os.environ.get("SGLANG_DSV41_MHC_IMPL", "baseline")
if _mode not in ("baseline", "sm120"):
    raise ValueError("SGLANG_DSV41_MHC_IMPL must be baseline or sm120")
_audit = os.environ.get("SGLANG_DSV41_MHC_SM120_AUDIT", "0") == "1"
_seen = set()


def final_policy(m: int) -> dict:
    """Pure CPU shape policy; every integer M is defined, without table lookup.

    A baseline ID retains the original public operator and its configuration.
    """
    if not isinstance(m, int) or isinstance(m, bool) or m < 0:
        raise ValueError("M must be a nonnegative integer")
    result = {
        name: {"id": "baseline"}
        for name in ("stats", "combine", "plain_combine", "post")
    }
    if not 0 < m <= 96:
        return result
    result["stats"] = {"id": "packed_only" if m <= 30 else "w2_packed"}
    if m > 25:
        parts = 2 if m <= 54 else 1
        result["combine"] = {"id": f"p{parts}_w8", "parts": parts, "warps": 8}
    if m in (10, 15, 24, 25):
        result["post"] = {"id": "b256_w8", "block": 256, "warps": 8}
    elif m in (70, 72, 96):
        result["post"] = {"id": "b2048_w4", "block": 2048, "warps": 4}
    return result


@lru_cache(maxsize=None)
def _is_sm120(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device) == (12, 0)


def _dense_cuda(x, *others):
    return (
        x.is_cuda
        and _is_sm120(x.device)
        and all(t.is_contiguous() and t.device == x.device for t in (x,) + others)
    )


def _record(operator, m, config, reason=None):
    if not _audit:
        return
    key = (_mode, operator, m, config["id"], reason)
    if key not in _seen:
        _seen.add(key)
        print(
            "MHC_SM120_DISPATCH "
            + json.dumps(
                {
                    "pid": os.getpid(),
                    "mode": _mode,
                    "operator": operator,
                    "m": m,
                    "config": config,
                    "fallback_reason": reason,
                    "policy": POLICY_VERSION,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
            flush=True,
        )


def hc_mix_stats_sinkhorn(
    x_flat,
    hc_fn,
    hc_scale,
    hc_base,
    hc_mult,
    sinkhorn_iters,
    rms_eps,
    hc_eps,
):
    m = x_flat.shape[0]
    cfg = final_policy(m)["stats"]
    supported = (
        _mode == "sm120"
        and cfg["id"] != "baseline"
        and x_flat.ndim == 2
        and x_flat.shape[1] == K
        and x_flat.dtype == torch.bfloat16
        and hc_mult == HC
        and hc_fn.shape == (MIX, K)
        and hc_fn.dtype == torch.float32
        and hc_scale.shape == (3,)
        and hc_scale.dtype == torch.float32
        and hc_base.shape == (MIX,)
        and hc_base.dtype == torch.float32
        and sinkhorn_iters == 20
        and _dense_cuda(x_flat, hc_fn, hc_scale, hc_base)
    )
    if not supported:
        _record("stats", m, {"id": "baseline"}, "mode_shape_layout_or_device")
        return native_stats(
            x_flat, hc_fn, hc_scale, hc_base, hc_mult, sinkhorn_iters, rms_eps, hc_eps
        )
    _record("stats", m, cfg)
    device = x_flat.device
    pre = torch.empty((m, HC), dtype=torch.float32, device=device)
    post = torch.empty_like(pre)
    comb = torch.empty((m, HC, HC), dtype=torch.float32, device=device)
    partial = torch.empty((SLICES, m, MIX), dtype=torch.float32, device=device)
    sq = torch.empty((SLICES, m), dtype=torch.float32, device=device)
    block_m = 8 if m <= 8 else 16
    warps = 4 if m <= 30 else 2
    _hc_mix_stats_partial_kernel[(triton.cdiv(m, block_m), SLICES)](
        x_flat,
        hc_fn,
        partial,
        sq,
        m,
        K,
        x_flat.stride(0),
        hc_fn.stride(0),
        MIX=MIX,
        MIX_PAD=32,
        NUM_SLICES=SLICES,
        BLOCK_M=block_m,
        BLOCK_K=64,
        DOT_PRECISION="tf32x3",
        num_warps=warps,
        num_stages=1,
    )
    _packed_reduce_sinkhorn_kernel[(m,)](
        partial,
        sq,
        hc_scale,
        hc_base,
        pre,
        post,
        comb,
        m,
        1.0 / K,
        rms_eps,
        MIX=MIX,
        HC=HC,
        NUM_SLICES=SLICES,
        ITERS=sinkhorn_iters,
        EPS=hc_eps,
        num_warps=1,
    )
    return pre, post, comb


def hc_combine_norm(x, pre, weight, eps):
    # The approved plain BF16 policy is exactly the original public wrapper.
    _record("plain_combine", x.shape[0], {"id": "baseline"})
    return native_combine_norm(x, pre, weight, eps)


def hc_combine_norm_mxfp8(x, pre, weight, eps):
    m = x.shape[0]
    cfg = final_policy(m)["combine"]
    supported = (
        _mode == "sm120"
        and cfg["id"] != "baseline"
        and x.ndim == 2
        and x.shape[1] == K
        and x.dtype == torch.bfloat16
        and pre.shape == (m, HC)
        and pre.dtype == torch.float32
        and weight.shape == (H,)
        and weight.dtype == torch.bfloat16
        and _dense_cuda(x, pre, weight)
    )
    if not supported:
        _record("combine", m, {"id": "baseline"}, "mode_shape_layout_or_device")
        # In particular M>128 retains the low-level wrapper's assertion.
        # The service's _combine routes those rows to plain BF16 itself.
        return native_combine_norm_mxfp8(x, pre, weight, eps)
    _record("combine", m, cfg)
    y = torch.empty((m, H), dtype=x.dtype, device=x.device)
    q, scales = _alloc(m, H, x.device)  # Includes the original zero padding.
    _hc_combine_norm_mxfp8_kernel[(m, cfg["parts"])](
        x,
        pre,
        weight,
        y,
        q,
        scales,
        SX=x.stride(0),
        SP=pre.stride(0),
        EPS=eps,
        K=H,
        BLOCK=8192,
        GROUPS=160,
        SLICE=H // cfg["parts"],
        num_warps=cfg["warps"],
    )
    return y, q, scales


def mhc_post_split_h(x, residual, post, comb, *, block_size=None):
    m = x.shape[0]
    cfg = final_policy(m)["post"]
    supported = (
        _mode == "sm120"
        and cfg["id"] != "baseline"
        and block_size is None
        and x.ndim == 2
        and x.shape[1] == H
        and x.dtype == torch.bfloat16
        and residual.shape == (m, HC, H)
        and residual.dtype == torch.bfloat16
        and post.shape == (m, HC)
        and post.dtype == torch.float32
        and comb.shape == (m, HC, HC)
        and comb.dtype == torch.float32
        and _dense_cuda(x, residual, post, comb)
    )
    if not supported:
        _record(
            "post", m, {"id": "baseline"}, "mode_shape_layout_device_or_explicit_block"
        )
        return native_post(x, residual, post, comb, block_size=block_size)
    _record("post", m, cfg)
    output = torch.empty_like(residual)
    _mhc_post_split_h_kernel[(m, triton.cdiv(H, cfg["block"]))](
        x,
        residual,
        post,
        comb,
        output,
        H=H,
        B=cfg["block"],
        num_warps=cfg["warps"],
        enable_fp_fusion=False,
    )
    return output


if _audit:
    print(
        "MHC_SM120_LOADED "
        + json.dumps(
            {
                "pid": os.getpid(),
                "mode": _mode,
                "policy": POLICY_VERSION,
                "file": __file__,
                "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            sort_keys=True,
        ),
        file=sys.stderr,
        flush=True,
    )
