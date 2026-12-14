"""Experimental Tensor Core PV with selective replay of the original FP32 tree.

The guard is an experimental tuning parameter, not a proof of equivalence.
PV output dimension is split into configurable blocks to reduce register pressure.
Native QK, online softmax probabilities, alphas and denominators are inputs.
Nothing here is deployed or qualified until capture and model tests pass.
"""
import triton
import triton.language as tl


@triton.jit
def _pv_bf16_three_term_flag(
    FP8, U8, BF16, I, L, P, A, S, O, QUEUE, COUNT,
    HEADS: tl.constexpr, TOP: tl.constexpr, PBS: tl.constexpr,
    PAGE: tl.constexpr, SI: tl.constexpr, HAS_LEN: tl.constexpr,
    GUARD: tl.constexpr, HM: tl.constexpr = 16, DN: tl.constexpr = 256,
):
    b = tl.program_id(0)
    h = tl.program_id(1) * HM + tl.arange(0, HM)
    d = tl.program_id(2) * DN + tl.arange(0, DN)
    t = tl.arange(0, 16)
    length = TOP
    if HAS_LEN:
        length = tl.minimum(tl.load(L + b), TOP)
    steps = tl.cdiv(TOP, 16)
    acc = tl.full((HM, DN), 0., tl.float32)
    absolute = tl.full((HM, DN), 0., tl.float32)
    for tile in range(0, TOP, 16):
        pos = tile + t
        slot = tl.load(I + b * SI + pos, mask=pos < TOP, other=-1)
        valid = (pos < length) & (slot >= 0)
        safe = tl.maximum(slot, 0)
        page = safe // PBS
        offset = safe % PBS
        address = page.to(tl.int64) * PAGE + offset.to(tl.int64) * 576
        nope = d < 448
        raw = tl.load(FP8 + address[:, None] + d[None, :],
                      mask=valid[:, None] & nope[None, :], other=0.).to(tl.float32)
        sb = tl.load(U8 + (page.to(tl.int64) * PAGE + PBS * 576 + offset.to(tl.int64) * 8)[:, None] + (d // 64)[None, :],
                     mask=valid[:, None] & nope[None, :], other=127)
        scale = (sb.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        kr = tl.load(BF16 + (address[:, None] + 448) // 2 + (d - 448)[None, :],
                     mask=valid[:, None] & ~nope[None, :], other=0.).to(tl.float32)
        kv = tl.where(nope[None, :], raw * scale, kr).to(tl.bfloat16)
        prob = tl.load(P + (b * HEADS + h[:, None]) * TOP + pos[None, :],
                       mask=(h[:, None] < HEADS) & (pos[None, :] < TOP), other=0.)
        alpha = tl.load(A + (b * HEADS + h) * steps + tile // 16, mask=h < HEADS, other=0.)
        hi = prob.to(tl.bfloat16)
        residual = prob - hi.to(tl.float32)
        lo = residual.to(tl.bfloat16)
        tail = (residual - lo.to(tl.float32)).to(tl.bfloat16)
        product = (tl.dot(hi, kv) + tl.dot(lo, kv)) + tl.dot(tail, kv)
        acc = tl.fma(acc, alpha[:, None], product)
        # A magnitude estimate includes cancellation in the numerator but not
        # in this positive sum; it is used to choose points for replay only.
        magnitude = tl.dot(hi, tl.abs(kv))
        absolute = tl.fma(absolute, alpha[:, None], magnitude)
    den = tl.load(S + b * HEADS + h, mask=h < HEADS, other=0.)
    safe_den = tl.where(den > 0., den, 1.)[:, None]
    value = acc / safe_den
    rounded = value.to(tl.bfloat16).to(tl.float32)
    rb = rounded.to(tl.uint32, bitcast=True)
    neighbor0 = (rb - 65536).to(tl.float32, bitcast=True)
    neighbor1 = (rb + 65536).to(tl.float32, bitcast=True)
    midpoint0 = rounded * .5 + neighbor0 * .5
    midpoint1 = rounded * .5 + neighbor1 * .5
    distance = tl.minimum(tl.abs(value - midpoint0), tl.abs(value - midpoint1))
    guard = GUARD * (absolute / safe_den)
    # Zero is an exact result for an empty attention row. Nonempty cancellation
    # to zero and nonfinite approximations are always replayed.
    finite = (tl.abs(value) < float('inf')) & (tl.abs(rounded) < float('inf'))
    needs = ((absolute > 0.) & ((distance <= guard) | (rounded == 0.))) | ~finite
    needs = needs & (h[:, None] < HEADS)
    linear = (b * HEADS + h[:, None]) * 512 + d[None, :]
    tl.store(O + linear, rounded, mask=h[:, None] < HEADS)
    flat_flags = tl.reshape(needs, (HM * DN,)).to(tl.int32)
    positions = tl.cumsum(flat_flags, 0) - 1
    count = tl.sum(flat_flags, 0)
    base = tl.atomic_add(COUNT, count, sem='relaxed')
    tl.store(QUEUE + base + positions, tl.reshape(linear, (HM * DN,)), mask=flat_flags != 0)


@triton.jit
def _repair_value(FP8, U8, BF16, I, b, d, tile, active,
                  PBS: tl.constexpr, PAGE: tl.constexpr, SI: tl.constexpr):
    slot = tl.load(I + b * SI + tile, mask=active, other=-1)
    valid = active & (slot >= 0)
    safe = tl.maximum(slot, 0)
    page = safe // PBS
    offset = safe % PBS
    address = page.to(tl.int64) * PAGE + offset.to(tl.int64) * 576
    nope = d < 448
    raw = tl.load(FP8 + address + d, mask=valid & nope, other=0.).to(tl.float32)
    sb = tl.load(U8 + page.to(tl.int64) * PAGE + PBS * 576 + offset.to(tl.int64) * 8 + d // 64,
                 mask=valid & nope, other=127)
    scale = (sb.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    rope = tl.load(BF16 + (address + 448) // 2 + d - 448,
                   mask=valid & ~nope, other=0.).to(tl.float32)
    return tl.where(nope, raw * scale, rope)


@triton.jit
def _repair_quad(FP8, U8, BF16, I, P, b, h, d, tile, length, active,
                 HEADS: tl.constexpr, TOP: tl.constexpr, PBS: tl.constexpr,
                 PAGE: tl.constexpr, SI: tl.constexpr):
    base = (b * HEADS + h) * TOP + tile
    p0 = tl.load(P + base, mask=active, other=0.)
    p1 = tl.load(P + base + 1, mask=active, other=0.)
    p2 = tl.load(P + base + 2, mask=active, other=0.)
    p3 = tl.load(P + base + 3, mask=active, other=0.)
    v0 = _repair_value(FP8, U8, BF16, I, b, d, tile, active & (tile < length), PBS, PAGE, SI)
    v1 = _repair_value(FP8, U8, BF16, I, b, d, tile + 1, active & (tile + 1 < length), PBS, PAGE, SI)
    v2 = _repair_value(FP8, U8, BF16, I, b, d, tile + 2, active & (tile + 2 < length), PBS, PAGE, SI)
    v3 = _repair_value(FP8, U8, BF16, I, b, d, tile + 3, active & (tile + 3 < length), PBS, PAGE, SI)
    return tl.fma(p0, v0, p2 * v2) + tl.fma(p1, v1, p3 * v3)


@triton.jit
def _pv_repair_points(
    FP8, U8, BF16, I, L, P, A, S, O, QUEUE, COUNT,
    HEADS: tl.constexpr, TOP: tl.constexpr, PBS: tl.constexpr,
    PAGE: tl.constexpr, SI: tl.constexpr, HAS_LEN: tl.constexpr,
    BLOCK: tl.constexpr = 128,
):
    total = tl.load(COUNT)
    start = tl.program_id(0) * BLOCK
    offsets = tl.arange(0, BLOCK)
    steps = tl.cdiv(TOP, 16)
    # Fixed-size persistent grid avoids a host read of the queue length and
    # avoids launching one CTA for every element of the maximum-size queue.
    while start < total:
        index = start + offsets
        active = index < total
        linear = tl.load(QUEUE + index, mask=active, other=0)
        b = linear // (HEADS * 512)
        h = (linear // 512) % HEADS
        d = linear % 512
        length = tl.full((BLOCK,), TOP, tl.int32)
        if HAS_LEN:
            length = tl.minimum(tl.load(L + b, mask=active, other=0), TOP)
        acc = tl.full((BLOCK,), 0., tl.float32)
        for tile in range(0, TOP, 16):
            q0 = _repair_quad(FP8, U8, BF16, I, P, b, h, d, tile, length, active, HEADS, TOP, PBS, PAGE, SI)
            q1 = _repair_quad(FP8, U8, BF16, I, P, b, h, d, tile + 4, length, active, HEADS, TOP, PBS, PAGE, SI)
            q2 = _repair_quad(FP8, U8, BF16, I, P, b, h, d, tile + 8, length, active, HEADS, TOP, PBS, PAGE, SI)
            q3 = _repair_quad(FP8, U8, BF16, I, P, b, h, d, tile + 12, length, active, HEADS, TOP, PBS, PAGE, SI)
            product = (q0 + q2) + (q1 + q3)
            alpha = tl.load(A + (b * HEADS + h) * steps + tile // 16, mask=active, other=0.)
            acc = tl.fma(acc, alpha, product)
        den = tl.load(S + b * HEADS + h, mask=active, other=0.)
        result = acc / tl.where(den > 0., den, 1.)
        tl.store(O + linear, result, mask=active)
        start += tl.num_programs(0) * BLOCK
