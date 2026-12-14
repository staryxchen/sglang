"""Experimental Tensor Core MLA matching the original partial-output rounding.

One CTA shares a gathered KV tile among 16 attention heads. The packed cache
and all indices retain the DSv4 page layout. No Q/weight quantization is added.
Probability hi+lo BF16 products approximate FP32 PV; original merge/sink retained.
"""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _load_kv(FP8, U8, BF16, slots, valid, dims,
             PBS: tl.constexpr, STRIDE: tl.constexpr):
    page = slots // PBS
    off = slots % PBS
    base = page.to(tl.int64) * STRIDE + off.to(tl.int64) * 576
    nope = dims < 448
    vf = tl.load(FP8 + base[:, None] + dims[None, :],
                 mask=valid[:, None] & nope[None, :], other=0.0).to(tl.float32)
    sb = page.to(tl.int64) * STRIDE + PBS*576 + off.to(tl.int64)*8
    sc = tl.load(U8 + sb[:, None] + (dims // 64)[None, :],
                 mask=valid[:, None] & nope[None, :], other=127)
    vf = vf * tl.exp2(sc.to(tl.float32)-127.)
    vr = tl.load(BF16 + (base[:, None]+448)//2 + (dims-448)[None, :],
                 mask=valid[:, None] & ~nope[None, :], other=0.0).to(tl.float32)
    return tl.where(nope[None, :], vf, vr).to(tl.bfloat16)


@triton.jit
def _sm120_mla_tensorcore_matched_kernel(Q, F1, U1, B1, I1, L1, F2, U2, B2, I2, L2, SINK, O, LSE,
            SCALE: tl.constexpr, HEADS: tl.constexpr,
            SQB: tl.constexpr, SQH: tl.constexpr,
            SI1: tl.constexpr, SI2: tl.constexpr,
            PBS1: tl.constexpr, PAGE1: tl.constexpr,
            PBS2: tl.constexpr, PAGE2: tl.constexpr,
            TOP1: tl.constexpr, TOP2: tl.constexpr,
            HAS_L1: tl.constexpr, HAS_L2: tl.constexpr,
            HAS_EXTRA: tl.constexpr, HAS_SINK: tl.constexpr,
            HM: tl.constexpr, TN: tl.constexpr):
    b = tl.program_id(0)
    heads = tl.program_id(1)*HM + tl.arange(0, HM)
    dims = tl.arange(0, 512)
    t = tl.arange(0, TN)
    q = tl.load(Q + b*SQB + heads[:, None]*SQH + dims[None, :],
                mask=heads[:, None] < HEADS, other=0)
    if HAS_SINK:
        sink = tl.load(SINK+heads, mask=heads < HEADS, other=-float('inf'))
        m = tl.maximum(sink*1.4426950408889634, -1.e30)
        den = tl.where(sink > -float('inf'), 1., 0.)
    else:
        m = tl.full((HM,), -1.e30, tl.float32)
        den = tl.zeros((HM,), tl.float32)
    acc = tl.zeros((HM, 512), tl.float32)
    n1 = TOP1
    if HAS_L1:
        n1 = tl.minimum(tl.load(L1+b), TOP1)
    for start in range(0, TOP1, TN):
        pos = start+t
        slots = tl.load(I1+b*SI1+pos, mask=pos < TOP1, other=-1)
        valid = (pos < n1) & (slots >= 0)
        kv = _load_kv(F1, U1, B1, tl.maximum(slots, 0), valid, dims, PBS1, PAGE1)
        logits = tl.dot(q, tl.trans(kv)) * (SCALE*1.4426950408889634)
        logits = tl.where(valid[None, :], logits, -1.e30)
        nm = tl.maximum(m, tl.max(logits, axis=1))
        alpha = tl.exp2(m-nm)
        prob = tl.where(valid[None, :], tl.exp2(logits-nm[:, None]), 0.)
        p_hi = prob.to(tl.bfloat16)
        p_lo = (prob-p_hi.to(tl.float32)).to(tl.bfloat16)
        acc = acc*alpha[:, None] + tl.dot(p_hi, kv) + tl.dot(p_lo, kv)
        den = den*alpha + tl.sum(prob, axis=1)
        m = nm
    if HAS_EXTRA:
        n2 = TOP2
        if HAS_L2:
            n2 = tl.minimum(tl.load(L2+b), TOP2)
        for start in range(0, TOP2, TN):
            pos = start+t
            slots = tl.load(I2+b*SI2+pos, mask=pos < TOP2, other=-1)
            valid = (pos < n2) & (slots >= 0)
            kv = _load_kv(F2, U2, B2, tl.maximum(slots, 0), valid, dims, PBS2, PAGE2)
            logits = tl.dot(q, tl.trans(kv)) * (SCALE*1.4426950408889634)
            logits = tl.where(valid[None, :], logits, -1.e30)
            nm = tl.maximum(m, tl.max(logits, axis=1))
            alpha = tl.exp2(m-nm)
            prob = tl.where(valid[None, :], tl.exp2(logits-nm[:, None]), 0.)
            p_hi = prob.to(tl.bfloat16)
            p_lo = (prob-p_hi.to(tl.float32)).to(tl.bfloat16)
            acc = acc*alpha[:, None] + tl.dot(p_hi, kv) + tl.dot(p_lo, kv)
            den = den*alpha + tl.sum(prob, axis=1)
            m = nm
    lse = tl.where(den > 0., m/1.4426950408889634 + tl.log(den), -float('inf'))
    tl.store(LSE + b*HEADS + heads, lse, mask=heads < HEADS)
    out = acc/tl.where(den > 0., den, 1.)[:, None]
    tl.store(O + b*HEADS*512 + heads[:, None]*512 + dims[None, :],
             out, mask=heads[:, None] < HEADS)


def _flash_mla_tensorcore_single(q, k_cache, indices, topk_length, attn_sink,
                         head_dim_v, softmax_scale, extra_k_cache=None,
                         extra_indices=None, extra_topk_length=None, *, tile=32):
    assert q.ndim == 4 and q.shape[1] == 1 and q.shape[-1] == head_dim_v == 512
    assert q.dtype == torch.bfloat16
    batch, _, heads, _ = q.shape
    head_block = 32 if heads >= 32 and os.environ.get("SGLANG_SM120_MLA_HEAD_BLOCK", "16") == "32" else 16
    q3 = q.squeeze(1)
    i1 = indices.reshape(batch, -1).contiguous()

    def views(cache):
        raw = cache.as_strided((cache.shape[0]*cache.stride(0),), (1,)).view(torch.uint8)
        return raw.view(torch.float8_e4m3fn), raw, raw.view(torch.bfloat16)

    f1, u1, b1 = views(k_cache)
    has_extra = extra_k_cache is not None and extra_indices is not None
    if has_extra:
        f2, u2, b2 = views(extra_k_cache)
        i2 = extra_indices.reshape(batch, -1).contiguous()
        pbs2, page2 = extra_k_cache.shape[1], extra_k_cache.stride(0)
    else:
        f2, u2, b2, i2 = f1, u1, b1, i1
        pbs2, page2 = k_cache.shape[1], k_cache.stride(0)
    out = torch.empty((batch, 1, heads, 512), dtype=q.dtype, device=q.device)
    lse = torch.empty((batch, 1, heads), dtype=torch.float32, device=q.device)
    _sm120_mla_tensorcore_matched_kernel[(batch, triton.cdiv(heads, head_block))](
        q3, f1, u1, b1, i1, topk_length if topk_length is not None else i1,
        f2, u2, b2, i2, extra_topk_length if extra_topk_length is not None else i2,
        attn_sink if attn_sink is not None else q3, out, lse,
        softmax_scale, heads, q3.stride(0), q3.stride(1), i1.stride(0), i2.stride(0),
        k_cache.shape[1], k_cache.stride(0), pbs2, page2, i1.shape[1],
        i2.shape[1] if has_extra else 0, topk_length is not None,
        extra_topk_length is not None, has_extra, attn_sink is not None, head_block, tile,
        num_warps=8, num_stages=1)
    return out, lse


def flash_mla_tensorcore(q, k_cache, indices, topk_length, attn_sink,
                         head_dim_v, softmax_scale, extra_k_cache=None,
                         extra_indices=None, extra_topk_length=None, *, tile=32):
    from sglang.kernels.ops.attention.flash_mla_sm120_triton import (
        _merge_partial_attn, _apply_attn_sink,
    )
    out, lse = _flash_mla_tensorcore_single(
        q, k_cache, indices, topk_length, None, head_dim_v, softmax_scale, tile=tile)
    if extra_k_cache is not None and extra_indices is not None:
        out2, lse2 = _flash_mla_tensorcore_single(
            q, extra_k_cache, extra_indices, extra_topk_length, None,
            head_dim_v, softmax_scale, tile=tile)
        out, lse = _merge_partial_attn(out, lse, out2, lse2)
    if attn_sink is not None:
        out, lse = _apply_attn_sink(out, lse, attn_sink)
    return out, lse.permute(0, 2, 1)
