"""Tensor-core sparse MLA for DeepSeek-V4.1 extends on SM120.

One CTA shares each gathered KV tile among ``HM`` heads and runs QK and PV on
tensor cores. The packed FP8/UE8M0/BF16 cache page layout is read in place.
PV uses a hi+lo BF16 split of the probabilities to approximate FP32
accumulation, so the partial output rounds like the native tiled kernel.
"""

import triton
import triton.language as tl


@triton.jit
def _load_kv(
    FP8, U8, BF16, slots, valid, dims, PBS: tl.constexpr, STRIDE: tl.constexpr
):
    page = slots // PBS
    off = slots % PBS
    base = page.to(tl.int64) * STRIDE + off.to(tl.int64) * 576
    nope = dims < 448
    vf = tl.load(
        FP8 + base[:, None] + dims[None, :],
        mask=valid[:, None] & nope[None, :],
        other=0.0,
    ).to(tl.float32)
    sb = page.to(tl.int64) * STRIDE + PBS * 576 + off.to(tl.int64) * 8
    sc = tl.load(
        U8 + sb[:, None] + (dims // 64)[None, :],
        mask=valid[:, None] & nope[None, :],
        other=127,
    )
    vf = vf * tl.exp2(sc.to(tl.float32) - 127.0)
    vr = tl.load(
        BF16 + (base[:, None] + 448) // 2 + (dims - 448)[None, :],
        mask=valid[:, None] & ~nope[None, :],
        other=0.0,
    ).to(tl.float32)
    return tl.where(nope[None, :], vf, vr).to(tl.bfloat16)


@triton.jit
def _sm120_mla_tensorcore_matched_kernel(
    Q,
    F1,
    U1,
    B1,
    I1,
    L1,
    F2,
    U2,
    B2,
    I2,
    L2,
    SINK,
    O,
    LSE,
    SCALE: tl.constexpr,
    HEADS: tl.constexpr,
    SQB: tl.constexpr,
    SQH: tl.constexpr,
    SI1: tl.constexpr,
    SI2: tl.constexpr,
    PBS1: tl.constexpr,
    PAGE1: tl.constexpr,
    PBS2: tl.constexpr,
    PAGE2: tl.constexpr,
    TOP1: tl.constexpr,
    TOP2: tl.constexpr,
    HAS_L1: tl.constexpr,
    HAS_L2: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    HM: tl.constexpr,
    TN: tl.constexpr,
):
    b = tl.program_id(0)
    heads = tl.program_id(1) * HM + tl.arange(0, HM)
    dims = tl.arange(0, 512)
    t = tl.arange(0, TN)
    q = tl.load(
        Q + b * SQB + heads[:, None] * SQH + dims[None, :],
        mask=heads[:, None] < HEADS,
        other=0,
    )
    if HAS_SINK:
        sink = tl.load(SINK + heads, mask=heads < HEADS, other=-float("inf"))
        m = tl.maximum(sink * 1.4426950408889634, -1.0e30)
        den = tl.where(sink > -float("inf"), 1.0, 0.0)
    else:
        m = tl.full((HM,), -1.0e30, tl.float32)
        den = tl.zeros((HM,), tl.float32)
    acc = tl.zeros((HM, 512), tl.float32)
    n1 = TOP1
    if HAS_L1:
        n1 = tl.minimum(tl.load(L1 + b), TOP1)
    for start in range(0, TOP1, TN):
        pos = start + t
        slots = tl.load(I1 + b * SI1 + pos, mask=pos < TOP1, other=-1)
        valid = (pos < n1) & (slots >= 0)
        kv = _load_kv(F1, U1, B1, tl.maximum(slots, 0), valid, dims, PBS1, PAGE1)
        logits = tl.dot(q, tl.trans(kv)) * (SCALE * 1.4426950408889634)
        logits = tl.where(valid[None, :], logits, -1.0e30)
        nm = tl.maximum(m, tl.max(logits, axis=1))
        alpha = tl.exp2(m - nm)
        prob = tl.where(valid[None, :], tl.exp2(logits - nm[:, None]), 0.0)
        p_hi = prob.to(tl.bfloat16)
        p_lo = (prob - p_hi.to(tl.float32)).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_hi, kv) + tl.dot(p_lo, kv)
        den = den * alpha + tl.sum(prob, axis=1)
        m = nm
    if HAS_EXTRA:
        n2 = TOP2
        if HAS_L2:
            n2 = tl.minimum(tl.load(L2 + b), TOP2)
        for start in range(0, TOP2, TN):
            pos = start + t
            slots = tl.load(I2 + b * SI2 + pos, mask=pos < TOP2, other=-1)
            valid = (pos < n2) & (slots >= 0)
            kv = _load_kv(F2, U2, B2, tl.maximum(slots, 0), valid, dims, PBS2, PAGE2)
            logits = tl.dot(q, tl.trans(kv)) * (SCALE * 1.4426950408889634)
            logits = tl.where(valid[None, :], logits, -1.0e30)
            nm = tl.maximum(m, tl.max(logits, axis=1))
            alpha = tl.exp2(m - nm)
            prob = tl.where(valid[None, :], tl.exp2(logits - nm[:, None]), 0.0)
            p_hi = prob.to(tl.bfloat16)
            p_lo = (prob - p_hi.to(tl.float32)).to(tl.bfloat16)
            acc = acc * alpha[:, None] + tl.dot(p_hi, kv) + tl.dot(p_lo, kv)
            den = den * alpha + tl.sum(prob, axis=1)
            m = nm
    lse = tl.where(den > 0.0, m / 1.4426950408889634 + tl.log(den), -float("inf"))
    tl.store(LSE + b * HEADS + heads, lse, mask=heads < HEADS)
    out = acc / tl.where(den > 0.0, den, 1.0)[:, None]
    tl.store(
        O + b * HEADS * 512 + heads[:, None] * 512 + dims[None, :],
        out,
        mask=heads[:, None] < HEADS,
    )

