"""Native port of NVIDIA fused_cake_stage_v006.py's exact K32 staging.

Qualification selects the division form matching this Torch/CUDA installation;
it must finish before any Cake graph captures the fused kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["groups"])
def _quantize_k32(X, C, S, groups, BG: tl.constexpr, DIV_RN: tl.constexpr):
    g = tl.program_id(0) * BG + tl.arange(0, BG)
    k = tl.arange(0, 32)
    value = tl.load(
        X + g[:, None] * 32 + k[None, :], g[:, None] < groups, other=0
    ).to(tl.float32)
    amax = tl.max(tl.abs(value), 1)
    ratio = tl.div_rn(amax, 448.0) if DIV_RN else amax * (1.0 / 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    exponent = tl.minimum(
        254,
        tl.maximum(0, ((bits >> 23) & 255) + (((bits & 0x7FFFFF) + 0x7FFFFF) >> 23)),
    )
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    code = (value * inverse[:, None]).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(C + g[:, None] * 32 + k[None, :], code, g[:, None] < groups)
    tl.store(S + g, exponent.to(tl.uint8), g < groups)


def quantize_into(x, codes, scales, *, div_rn: bool) -> None:
    """Write contiguous BF16 activations directly to fixed workspace buffers."""
    groups = x.numel() // 32
    if groups:
        _quantize_k32[(triton.cdiv(groups, 32),)](
            x, codes, scales, groups, 32, div_rn, num_warps=4
        )


def qualify_fused_quantization() -> bool:
    """Return the byte-exact division form, or fail before serving/capture.

    Constant groups cover every finite BF16 maximum; two independent seeded
    permutations exercise intra-group ratios and FP8 rounding boundaries.
    """
    from .cake_staging import quantize_activations_k32

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Cake fused staging must be qualified before graph capture")
    raw = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    values = raw.view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    rows = triton.cdiv(values.numel() * 32, 5120)
    x = torch.zeros(rows * 5120, dtype=torch.bfloat16, device="cuda")
    x[: values.numel() * 32].copy_(values.repeat_interleave(32))
    x = x.reshape(rows, 5120)
    cases = [x]
    generator = torch.Generator(device="cuda").manual_seed(20261024)
    for _ in range(2):
        permutation = torch.randperm(x.numel(), device="cuda", generator=generator)
        cases.append(x.flatten()[permutation].reshape_as(x))
    candidates = []
    for div_rn in (False, True):
        passed = True
        for value in cases:
            reference_codes, reference_scales = quantize_activations_k32(value)
            codes = torch.empty_like(reference_codes)
            scales = torch.empty_like(reference_scales)
            quantize_into(value, codes, scales, div_rn=div_rn)
            codes_equal = torch.equal(codes, reference_codes)
            scales_equal = torch.equal(scales, reference_scales)
            passed &= codes_equal and scales_equal
        if passed:
            candidates.append(div_rn)
    if not candidates:
        raise RuntimeError("Fused Cake quantization differs from Torch codes/scales")
    return candidates[0]
