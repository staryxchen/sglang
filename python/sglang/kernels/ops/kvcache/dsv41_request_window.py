"""Build SWA workspace indices and copy packed rows for request rings."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_packed_row(
    src,
    dst,
    src_row,
    dst_row,
    read_valid,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    src_byte = tl.where(
        col < DATA,
        (src_row % PAGE) * DATA + col,
        PAGE * DATA + (src_row % PAGE) * SCALE + col - DATA,
    )
    dst_byte = tl.where(
        col < DATA,
        (dst_row % PAGE) * DATA + col,
        PAGE * DATA + (dst_row % PAGE) * SCALE + col - DATA,
    )
    mask = col < DATA + SCALE
    value = tl.load(
        src + (src_row // PAGE) * SRC_STRIDE + src_byte, mask & read_valid, other=0
    )
    tl.store(dst + (dst_row // PAGE) * DST_STRIDE + dst_byte, value, mask)


@triton.jit
def _gather_history(
    src,
    dst,
    history_src,
    valid,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    live = tl.load(valid + row)
    loc = tl.load(history_src + row, live, other=0).to(tl.int64)
    _copy_packed_row(
        src, dst, loc, row, live, SRC_STRIDE, DST_STRIDE, PAGE, DATA, SCALE, BLOCK
    )


@triton.jit
def _commit_tail(
    src,
    dst,
    tags,
    rows,
    write_loc,
    req,
    pos,
    SRC_STRIDE: tl.constexpr,
    DST_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    CAPACITY: tl.constexpr,
    DATA: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.load(rows + tl.program_id(0)).to(tl.int64)
    if row >= 0:
        source = tl.load(write_loc + row).to(tl.int64)
        position = tl.load(pos + row).to(tl.int64)
        target = tl.load(req + row).to(tl.int64) * CAPACITY + position % CAPACITY
        _copy_packed_row(
            src,
            dst,
            source,
            target,
            True,
            SRC_STRIDE,
            DST_STRIDE,
            PAGE,
            DATA,
            SCALE,
            BLOCK,
        )
        tl.store(tags + target, position)


def _check_buffers(src, dst, page_size, layout):
    if (
        src.dtype != torch.uint8
        or dst.dtype != torch.uint8
        or src.ndim != 2
        or dst.ndim != 2
        or src.device != dst.device
        or not src.is_cuda
        or src.stride(1) != 1
        or dst.stride(1) != 1
        or page_size <= 0
        or min(src.shape[1], dst.shape[1]) < page_size * layout.bytes_per_token
    ):
        raise ValueError(
            "Request-window copy requires matching CUDA packed uint8 pages"
        )


def gather_history(src, dst, window, *, page_size, layout):
    _check_buffers(src, dst, page_size, layout)
    _gather_history[(window.history_src.numel(),)](
        src,
        dst,
        window.history_src,
        window.history_valid,
        src.stride(0),
        dst.stride(0),
        page_size,
        layout.data_bytes,
        layout.scale_bytes,
        triton.next_power_of_2(layout.bytes_per_token),
        num_warps=4,
    )


def commit_tail(src, dst, tags, window, *, page_size, capacity, layout):
    _check_buffers(src, dst, page_size, layout)
    _commit_tail[(window.commit_rows.numel(),)](
        src,
        dst,
        tags,
        window.commit_rows,
        window.write_loc,
        window.req,
        window.pos,
        src.stride(0),
        dst.stride(0),
        page_size,
        capacity,
        layout.data_bytes,
        layout.scale_bytes,
        triton.next_power_of_2(layout.bytes_per_token),
        num_warps=4,
    )


@triton.jit
def _make_window_indices(
    pos,
    first_pos,
    groups,
    floor,
    indices,
    lengths,
    num_rows,
    history_rows,
    POS_STRIDE: tl.constexpr,
    FLOOR_STRIDE: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    col = tl.arange(0, BLOCK_W)
    live_row = row < num_rows
    position = tl.load(pos + row * POS_STRIDE, live_row, other=0)
    first = tl.load(first_pos + row, live_row, other=0)
    group = tl.load(groups + row, live_row, other=0)
    if HAS_FLOOR:
        earliest = tl.maximum(tl.load(floor + row * FLOOR_STRIDE, live_row, other=0), 0)
    else:
        earliest = 0
    count = tl.minimum(tl.maximum(position - earliest + 1, 0), WINDOW)
    seen = position[:, None] - col[None, :]
    history = group[:, None] * WINDOW + seen - first[:, None] + WINDOW
    extend = history_rows + row[:, None] - col[None, :]
    slot = tl.where(seen < first[:, None], history, extend)
    valid = col[None, :] < count[:, None]
    tl.store(
        indices + row.to(tl.int64)[:, None] * WINDOW + col[None, :],
        tl.where(valid, slot, -1),
        live_row[:, None] & (col[None, :] < WINDOW),
    )
    tl.store(lengths + row, count, live_row)


def make_window_indices(pos, first_pos, group, floor, *, window, history_rows):
    num_rows = pos.numel()
    indices = torch.empty((num_rows, window), device=pos.device, dtype=torch.int32)
    lengths = torch.empty(num_rows, device=pos.device, dtype=torch.int32)
    block_rows = 16
    _make_window_indices[(triton.cdiv(num_rows, block_rows),)](
        pos,
        first_pos,
        group,
        floor if floor is not None else pos,
        indices,
        lengths,
        num_rows,
        history_rows,
        POS_STRIDE=pos.stride(0),
        FLOOR_STRIDE=floor.stride(0) if floor is not None else 1,
        WINDOW=window,
        HAS_FLOOR=floor is not None,
        BLOCK_R=block_rows,
        BLOCK_W=triton.next_power_of_2(window),
        num_warps=4,
    )
    return indices, lengths
