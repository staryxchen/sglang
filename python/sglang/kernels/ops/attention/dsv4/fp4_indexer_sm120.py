"""Paged FP4 index logits on SM120, including DSPARK target-verify fast paths."""
from dataclasses import dataclass
from functools import lru_cache
import torch
import triton
import triton.language as tl

INDEX_K_PAYLOAD_BYTES = tl.constexpr(64)
INDEX_K_SCALE_BYTES = tl.constexpr(4)
_DEFAULTS = dict(dense_workers=32, sparse_workers=0, short_mask_threshold=16384,
                 init_workers=8, compact_workers=16, dense_threshold_percent=50)
_OPTIONS = dict(_DEFAULTS)

def configure(options):
    global _OPTIONS
    unknown = set(options) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration: {unknown}")
    _OPTIONS = dict(_DEFAULTS, **options)

@lru_cache(None)
def _num_sms(index):
    return torch.cuda.get_device_properties(index).multi_processor_count

@triton.jit
def _e2m1_decode(code):
    # code: uint 0..15 -> e2m1 value. exp = bits 2..1, mantissa = bit 0, sign = bit 3.
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    sub = m * 0.5
    nor = (1.0 + m * 0.5) * tl.exp2((e - 1).to(tl.float32))
    v = tl.where(e == 0, sub, nor)
    return tl.where((code >> 3) == 1, -v, v)

@triton.jit
def _fp4_index_logits_tile(
    q_ptr,
    w_ptr,
    table_ptr,
    b,
    slot,
    valid,
    page_size,
    row_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
):
    offs_h = tl.arange(0, H)
    offs_i = tl.arange(0, HALF_D)
    page = slot // page_size
    off = slot % page_size
    row_base = page * row_stride
    # K payload: [BLOCK_L, HALF_D] uint8
    pay = tl.load(
        table_ptr
        + row_base[:, None]
        + off[:, None] * INDEX_K_PAYLOAD_BYTES
        + offs_i[None, :],
        mask=valid[:, None],
        other=0,
    )
    low = _e2m1_decode(pay & 0x0F)
    high = _e2m1_decode((pay >> 4) & 0x0F)
    # e8m0 block scales: element j uses block j // 32 -> byte i uses block i // 16.
    sc_idx = offs_i // 16
    exps = tl.load(
        table_ptr
        + row_base[:, None]
        + page_size * INDEX_K_PAYLOAD_BYTES
        + off[:, None] * INDEX_K_SCALE_BYTES
        + sc_idx[None, :],
        mask=valid[:, None],
        other=127,
    )
    scale = tl.exp2(exps.to(tl.float32) - 127.0)
    k_low = (low * scale).to(tl.bfloat16)  # [BLOCK_L, HALF_D] elements 2i
    k_high = (high * scale).to(tl.bfloat16)  # elements 2i+1

    # queries: even / odd elements, [H, HALF_D] bf16
    q_even = tl.load(
        q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :]
    )
    q_odd = tl.load(
        q_ptr + b * stride_qb + offs_h[:, None] * stride_qh + 2 * offs_i[None, :] + 1
    )

    acc = tl.dot(q_even, tl.trans(k_low))  # [H, BLOCK_L] fp32
    acc += tl.dot(q_odd, tl.trans(k_high))
    # reference rounding points: bf16 dot -> relu -> * bf16 weight -> bf16 -> sum -> bf16
    s = acc.to(tl.bfloat16).to(tl.float32)
    s = tl.maximum(s, 0.0)
    w = tl.load(w_ptr + b * stride_wb + offs_h).to(tl.float32)
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
    logit = tl.where(valid, logit, float("-inf"))
    return logit


_decode = _e2m1_decode
_baseline_tile = _fp4_index_logits_tile

@triton.jit
def _tile(q_even, q_odd, w, table_ptr, slot, valid,
          PAGE_SIZE: tl.constexpr, ROW_STRIDE: tl.constexpr,
          HALF_D: tl.constexpr):
    i = tl.arange(0, HALF_D)
    page = slot // PAGE_SIZE
    off = slot % PAGE_SIZE
    base = page * ROW_STRIDE
    pay = tl.load(table_ptr + base[:, None] + off[:, None] * 64 + i[None, :],
                  mask=valid[:, None], other=0)
    low = _decode(pay & 15)
    high = _decode((pay >> 4) & 15)
    exps = tl.load(table_ptr + base[:, None] + PAGE_SIZE * 64
                   + off[:, None] * 4 + (i // 16)[None, :],
                   mask=valid[:, None], other=127)
    scale = tl.exp2(exps.to(tl.float32) - 127.0)
    k_low = (low * scale).to(tl.bfloat16)
    k_high = (high * scale).to(tl.bfloat16)
    acc = tl.dot(q_even, tl.trans(k_low))
    acc += tl.dot(q_odd, tl.trans(k_high))
    s = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.)
    s = (s * w[:, None]).to(tl.bfloat16).to(tl.float32)
    logit = tl.sum(s, axis=0).to(tl.bfloat16).to(tl.float32)
    return tl.where(valid, logit, float('-inf'))

@triton.jit
def _dense_kernel(q_ptr, w_ptr, req_ptr, req_table_ptr, lens_ptr,
            table_ptr, mask_ptr, out_ptr, L,
            PAGE_SIZE: tl.constexpr, ROW_STRIDE: tl.constexpr,
            REQ_STRIDE: tl.constexpr, MASK_STRIDE: tl.constexpr,
            OUT_STRIDE: tl.constexpr, QB: tl.constexpr, QH: tl.constexpr,
            WB: tl.constexpr, H: tl.constexpr, RATIO: tl.constexpr,
            HAS_MASK: tl.constexpr, BLOCK_L: tl.constexpr,
            SKIP_EMPTY: tl.constexpr):
    b = tl.program_id(0)
    n_vis = tl.minimum(tl.load(lens_ptr + b), L)
    req = tl.load(req_ptr + b).to(tl.int64)
    h = tl.arange(0, H)
    i = tl.arange(0, 64)
    # Queries and weights are invariant across this CTA's persistent key tiles.
    q_even = tl.load(q_ptr + b * QB + h[:, None] * QH + 2 * i[None, :])
    q_odd = tl.load(q_ptr + b * QB + h[:, None] * QH + 2 * i[None, :] + 1)
    w = tl.load(w_ptr + b * WB + h).to(tl.float32)
    for tile in range(tl.program_id(1), tl.cdiv(n_vis, BLOCK_L), tl.num_programs(1)):
        pos = tile * BLOCK_L + tl.arange(0, BLOCK_L)
        valid = pos < n_vis
        if HAS_MASK:
            valid = valid & tl.load(mask_ptr + b * MASK_STRIDE + pos,
                                    mask=pos < n_vis, other=False)
        if SKIP_EMPTY and HAS_MASK:
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                slot = tl.load(req_table_ptr + req * REQ_STRIDE + pos * RATIO,
                               mask=valid, other=0).to(tl.int64) // RATIO
                score = _tile(q_even, q_odd, w, table_ptr, slot, valid,
                              PAGE_SIZE, ROW_STRIDE, 64)
                tl.store(out_ptr + b * OUT_STRIDE + pos, score, mask=pos < L)
            else:
                tl.store(out_ptr + b * OUT_STRIDE + pos, float('-inf'), mask=pos < L)
        else:
            slot = tl.load(req_table_ptr + req * REQ_STRIDE + pos * RATIO,
                           mask=valid, other=0).to(tl.int64) // RATIO
            score = _tile(q_even, q_odd, w, table_ptr, slot, valid,
                          PAGE_SIZE, ROW_STRIDE, 64)
            tl.store(out_ptr + b * OUT_STRIDE + pos, score, mask=pos < L)

@triton.jit
def _initialize_visible_scores(
    Out,
    Counts,
    Lens,
    L,
    OUT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    worker = tl.program_id(1)
    if worker == 0:
        tl.store(Counts + row, 0)
    n_vis = tl.minimum(tl.load(Lens + row), L)
    for tile in range(worker, tl.cdiv(n_vis, BLOCK), tl.num_programs(1)):
        pos = tile * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            Out + row.to(tl.int64) * OUT_STRIDE + pos,
            -float("inf"),
            mask=pos < n_vis,
        )

@triton.jit
def _compact_selected_positions(
    Mask,
    Lens,
    Indices,
    Counts,
    L,
    MASK_STRIDE: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    worker = tl.program_id(1)
    n_vis = tl.minimum(tl.load(Lens + row), L)
    for tile in range(worker, tl.cdiv(n_vis, BLOCK), tl.num_programs(1)):
        pos = tile * BLOCK + tl.arange(0, BLOCK)
        selected = tl.load(
            Mask + row.to(tl.int64) * MASK_STRIDE + pos,
            mask=pos < n_vis,
            other=False,
        ).to(tl.int1)
        flags = selected.to(tl.int32)
        count = tl.sum(flags, axis=0)
        if count > 0:
            # Every CTA receives a disjoint segment, independent of execution
            # order. The next kernel starts only after all these writes finish.
            base = tl.atomic_add(Counts + row, count, sem="relaxed")
            prefix = tl.cumsum(flags, axis=0) - 1
            tl.store(
                Indices + row.to(tl.int64) * INDEX_STRIDE + base + prefix,
                pos,
                mask=selected,
            )

@triton.jit
def _score_compacted_positions(
    Q,
    W,
    Req,
    ReqTable,
    Table,
    Indices,
    Counts,
    Lens,
    Mask,
    Out,
    L,
    page_size: tl.constexpr,
    row_stride: tl.constexpr,
    req_stride,
    index_stride,
    mask_stride,
    out_stride,
    stride_qb,
    stride_qh,
    stride_wb,
    H: tl.constexpr,
    HALF_D: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK_L: tl.constexpr,
    DENSE_THRESHOLD_PERCENT: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(Counts + row)
    n_vis = tl.minimum(tl.load(Lens + row), L)
    req = tl.load(Req + row).to(tl.int64)
    h = tl.arange(0, H)
    i = tl.arange(0, HALF_D)
    qe = tl.load(Q + row * stride_qb + h[:, None] * stride_qh + 2 * i[None, :])
    qo = tl.load(Q + row * stride_qb + h[:, None] * stride_qh + 2 * i[None, :] + 1)
    w = tl.load(W + row * stride_wb + h).to(tl.float32)
    # Choose at replay time. A fixed graph can therefore alternate arbitrary
    # sparse/dense masks and live lengths without recapture or a host sync.
    if count.to(tl.int64) * 100 > n_vis.to(tl.int64) * DENSE_THRESHOLD_PERCENT:
        for tile in range(tl.program_id(1), tl.cdiv(n_vis, 64), tl.num_programs(1)):
            dense_pos = tile * 64 + tl.arange(0, 64)
            dense_valid = (dense_pos < n_vis) & tl.load(
                Mask + row.to(tl.int64) * mask_stride + dense_pos,
                mask=dense_pos < n_vis,
                other=False,
            )
            dense_slot = (
                tl.load(
                    ReqTable + req * req_stride + dense_pos * RATIO,
                    mask=dense_valid,
                    other=0,
                ).to(tl.int64)
                // RATIO
            )
            dense_scores = _tile(qe, qo, w, Table, dense_slot, dense_valid, page_size, row_stride, HALF_D)
            tl.store(
                Out + row.to(tl.int64) * out_stride + dense_pos,
                dense_scores,
                mask=dense_pos < n_vis,
            )
    else:
        for tile in range(tl.program_id(1), tl.cdiv(count, BLOCK_L), tl.num_programs(1)):
            compact_pos = tile * BLOCK_L + tl.arange(0, BLOCK_L)
            valid = compact_pos < count
            pos = tl.load(
                Indices + row.to(tl.int64) * index_stride + compact_pos,
                mask=valid,
                other=0,
            ).to(tl.int64)
            slot = (
                tl.load(
                    ReqTable + req * req_stride + pos * RATIO,
                    mask=valid,
                    other=0,
                ).to(tl.int64)
                // RATIO
            )
            scores = _tile(qe, qo, w, Table, slot, valid, page_size, row_stride, HALF_D)
            tl.store(Out + row.to(tl.int64) * out_stride + pos, scores, mask=valid)

@triton.jit
def _as_float(code):
    bits = code.to(tl.uint32)
    mag = bits & 7
    sign = (bits & 8) << 28
    raw = tl.where(mag >= 2, 0x3F000000 + (mag << 22), tl.where(mag == 1, 0x3F000000, 0))
    return (sign | raw).to(tl.float32, bitcast=True)


@triton.jit
def _load_keys(table, req_table, req, pos, valid, PAGE:tl.constexpr, STRIDE:tl.constexpr,
               REQ_STRIDE:tl.constexpr, RATIO:tl.constexpr):
    slot = tl.load(req_table + req * REQ_STRIDE + pos * RATIO, valid, other=0).to(tl.int64) // RATIO
    offset = slot % PAGE
    base = (slot // PAGE) * STRIDE
    byte = tl.arange(0, 64)
    pay = tl.load(table + (base + offset * 64)[:, None] + byte[None, :], valid[:, None], other=0)
    exp = tl.load(table + (base + PAGE * 64 + offset * 4)[:, None] + (byte // 16)[None, :],
                  valid[:, None], other=127)
    scale = tl.exp2(exp.to(tl.float32) - 127.)
    return (_as_float(pay & 15) * scale).to(tl.bfloat16), (_as_float(pay >> 4) * scale).to(tl.bfloat16)


@triton.jit
def _load_query(q,w,row,QB:tl.constexpr,QH:tl.constexpr,WB:tl.constexpr):
    h = tl.arange(0, 32)
    i = tl.arange(0, 64)
    ptr = q + row*QB + h[:,None]*QH + 2*i[None,:]
    return tl.load(ptr), tl.load(ptr+1), tl.load(w+row*WB+h).to(tl.float32)


@triton.jit
def _score(qe,qo,w,kl,kh):
    acc = tl.dot(qe, tl.trans(kl))
    acc += tl.dot(qo, tl.trans(kh))
    s = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.)
    s = (s * w[:,None]).to(tl.bfloat16).to(tl.float32)
    return tl.sum(s,axis=0).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _dense_grouped(q,w,req,req_table,lens,table,out,capacity,
           M:tl.constexpr,PAGE:tl.constexpr,STRIDE:tl.constexpr,REQ_STRIDE:tl.constexpr,
           OUT_STRIDE:tl.constexpr,QB:tl.constexpr,QH:tl.constexpr,WB:tl.constexpr,
           RATIO:tl.constexpr,BLOCK:tl.constexpr,GROUP:tl.constexpr):
    row=tl.program_id(0)*GROUP
    tl.static_assert(GROUP==6)
    lane=tl.arange(0,8)
    req0=tl.load(req+row).to(tl.int64)
    exists=(lane<GROUP)&(row+lane<M)
    request_ids=tl.load(req+row+lane,exists,other=0).to(tl.int64)
    coincident=tl.sum((exists & (request_ids!=req0)).to(tl.int32),axis=0)==0
    if coincident:
        end=tl.minimum(tl.max(tl.load(lens+row+lane,exists,other=0),axis=0),capacity)
        for tile in range(tl.program_id(1),tl.cdiv(end,BLOCK),tl.num_programs(1)):
            pos=tile*BLOCK+tl.arange(0,BLOCK)
            kl,kh=_load_keys(table,req_table,req0,pos,pos<end,PAGE,STRIDE,REQ_STRIDE,RATIO)
            for idx in tl.static_range(GROUP):
                qrow=tl.minimum(row+idx,M-1)
                row_len=tl.where(row+idx<M,tl.minimum(tl.load(lens+qrow),capacity),0)
                qe,qo,ww=_load_query(q,w,qrow,QB,QH,WB)
                v=_score(qe,qo,ww,kl,kh)
                tl.store(out+qrow.to(tl.int64)*OUT_STRIDE+pos,v,pos<row_len)
    else:
        for idx in range(GROUP):
            qrow=tl.minimum(row+idx,M-1)
            row_len=tl.where(row+idx<M,tl.minimum(tl.load(lens+qrow),capacity),0)
            request=tl.load(req+qrow).to(tl.int64)
            qe,qo,ww=_load_query(q,w,qrow,QB,QH,WB)
            for tile in range(tl.program_id(1),tl.cdiv(row_len,BLOCK),tl.num_programs(1)):
                pos=tile*BLOCK+tl.arange(0,BLOCK)
                kl,kh=_load_keys(table,req_table,request,pos,pos<row_len,PAGE,STRIDE,REQ_STRIDE,RATIO)
                v=_score(qe,qo,ww,kl,kh)
                tl.store(out+qrow.to(tl.int64)*OUT_STRIDE+pos,v,pos<row_len)


@triton.jit
def _fill_missing_and_compact(
    Mask, Lens, Indices, Counts, Out, L,
    MASK_STRIDE: tl.constexpr, INDEX_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    worker = tl.program_id(1)
    n_vis = tl.minimum(tl.load(Lens + row), L)
    offset = row.to(tl.int64)
    for tile in range(worker, tl.cdiv(n_vis, BLOCK), tl.num_programs(1)):
        pos = tile * BLOCK + tl.arange(0, BLOCK)
        live = pos < n_vis
        selected = tl.load(Mask + offset * MASK_STRIDE + pos, mask=live, other=False).to(tl.int1)
        tl.store(Out + offset * OUT_STRIDE + pos, -float("inf"), mask=live & ~selected)
        flags = selected.to(tl.int32)
        count = tl.sum(flags, axis=0)
        if count > 0:
            base = tl.atomic_add(Counts + row, count, sem="relaxed")
            idx = base + tl.cumsum(flags, axis=0) - 1
            tl.store(Indices + offset * INDEX_STRIDE + idx, pos, mask=selected)


@dataclass
class Workspace:
    out: torch.Tensor
    indices: torch.Tensor | None
    counts: torch.Tensor | None


def select_route(rows, max_len, has_candidate_mask, *, is_target_verify):
    """Dispatch on host metadata only; max_len is the graph capacity, not a live length."""
    if not rows or not max_len:
        return "empty"
    eligible = is_target_verify and 0 < rows <= 96
    if not has_candidate_mask:
        return "dense_six64g8" if eligible else "baseline_dense"
    if max_len <= _OPTIONS["short_mask_threshold"]:
        return "baseline_masked_dense"
    return "masked_fused" if eligible else "baseline_masked_compact"


def make_workspace(q, max_len, candidate_mask=None):
    rows = q.shape[0]
    out = torch.empty((rows, triton.cdiv(max_len, 8) * 8), device=q.device, dtype=torch.float32)
    if rows and candidate_mask is not None and max_len > _OPTIONS["short_mask_threshold"]:
        indices = torch.empty((rows, max_len), device=q.device, dtype=torch.int32)
        counts = torch.empty((rows,), device=q.device, dtype=torch.int32)
        return Workspace(out, indices, counts)
    return Workspace(out, None, None)


def fp4_index_logits_paged_sm120(q, weights, req, req_table, lens, table,
                          page_size, max_len, ratio, candidate_mask=None, *,
                          is_target_verify=False, workspace=None):
    """Return FP32 scores; only columns below each row's live length are defined.

    Opt in only for DSPARK target verify (six rows per request). If supplied,
    workspace belongs to this call/stream until consumption is complete.
    """
    assert q.dtype == torch.bfloat16 and q.ndim == 3 and q.shape[1:] == (32, 128)
    assert table.dtype == torch.uint8 and table.ndim == 2 and table.stride(1) == 1
    assert page_size in (64, 128) and table.shape[1] >= page_size * 68
    assert ratio in (1, 2) and 0 <= max_len <= req_table.shape[1] // ratio
    assert req_table.stride(1) == 1
    rows, heads, _ = q.shape
    assert 0 <= rows <= 384
    if candidate_mask is not None:
        assert candidate_mask.dtype == torch.bool and candidate_mask.shape[0] == rows
        assert candidate_mask.shape[1] >= max_len and candidate_mask.stride(1) == 1
    q = q.contiguous()
    weights = weights.to(torch.bfloat16).contiguous()
    req, lens = req.contiguous(), lens.contiguous()
    route = select_route(rows, max_len, candidate_mask is not None, is_target_verify=is_target_verify)
    if workspace is None:
        workspace = make_workspace(q, max_len, candidate_mask)
    out = workspace.out
    assert out.device == q.device and out.dtype == torch.float32 and out.is_contiguous()
    assert out.shape == (rows, triton.cdiv(max_len, 8) * 8)
    if route == "empty":
        return out[:, :max_len]
    opts = _OPTIONS
    sms = _num_sms(q.device.index)
    if route == "dense_six64g8":
        groups = triton.cdiv(rows, 6)
        workers = min(triton.cdiv(max_len, 64), triton.cdiv(sms * 8, groups))
        _dense_grouped[(groups, workers)](
            q, weights, req, req_table, lens, table, out, max_len, rows,
            page_size, table.stride(0), req_table.stride(0), out.stride(0),
            q.stride(0), q.stride(1), weights.stride(0), ratio, 64, 6, num_warps=4)
    elif route in ("baseline_dense", "baseline_masked_dense"):
        workers = min(triton.cdiv(max_len, 64), triton.cdiv(sms * opts['dense_workers'], rows))
        _dense_kernel[(rows, workers)](
            q, weights, req, req_table, lens, table, candidate_mask, out, max_len,
            page_size, table.stride(0), req_table.stride(0),
            candidate_mask.stride(0) if candidate_mask is not None else 0,
            out.stride(0), q.stride(0), q.stride(1), weights.stride(0), heads, ratio,
            candidate_mask is not None, 64, candidate_mask is not None,
            num_warps=4,
        )
    else:
        indices, counts = workspace.indices, workspace.counts
        assert indices is not None and counts is not None
        assert indices.device == counts.device == q.device and indices.dtype == counts.dtype == torch.int32
        assert indices.shape == (rows, max_len) and counts.shape == (rows,)
        assert indices.is_contiguous() and counts.is_contiguous()
        compact_workers = min(triton.cdiv(max_len, 1024), triton.cdiv(sms * opts["compact_workers"], rows))
        if route == "masked_fused":
            counts.zero_()
            _fill_missing_and_compact[(rows, compact_workers)](
                candidate_mask, lens, indices, counts, out, max_len,
                MASK_STRIDE=candidate_mask.stride(0), INDEX_STRIDE=indices.stride(0),
                OUT_STRIDE=out.stride(0), BLOCK=1024, num_warps=4)
        else:
            init_workers = min(triton.cdiv(max_len, 1024), triton.cdiv(sms * opts["init_workers"], rows))
            _initialize_visible_scores[(rows, init_workers)](
                out, counts, lens, max_len, OUT_STRIDE=out.stride(0), BLOCK=1024, num_warps=4)
            _compact_selected_positions[(rows, compact_workers)](
                candidate_mask, lens, indices, counts, max_len,
                MASK_STRIDE=candidate_mask.stride(0), INDEX_STRIDE=indices.stride(0),
                BLOCK=1024, num_warps=4)
        score_multiplier = opts['sparse_workers'] or (8 if rows <= 12 else 16)
        workers = min(triton.cdiv(max_len, 64), triton.cdiv(sms * score_multiplier, rows))
        _score_compacted_positions[(rows, workers)](
            q, weights, req, req_table, table, indices, counts, lens, candidate_mask,
            out, max_len, page_size, table.stride(0), req_table.stride(0), indices.stride(0),
            candidate_mask.stride(0), out.stride(0), q.stride(0), q.stride(1), weights.stride(0),
            H=heads, HALF_D=64, RATIO=ratio, BLOCK_L=64,
            DENSE_THRESHOLD_PERCENT=opts['dense_threshold_percent'], num_warps=4,
        )
    return out[:, :max_len]
