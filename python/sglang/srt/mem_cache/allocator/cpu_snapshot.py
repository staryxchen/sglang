"""Versioned CPU receipts for page-aligned FlexKV restore destinations."""

import weakref

import torch


def version(value):
    try:
        return value._version
    except (AttributeError, RuntimeError):
        return None


def attach_receipt(result, pages, page_size):
    """Snapshot the exact FULL and SWA slot lists without aliasing free pages."""
    try:
        if version(result) is None:
            return False
        if page_size <= 0 or len(pages) != 2:
            return False
        if any(
            value.device.type != "cpu" or value.dtype != torch.int64 or value.ndim != 1
            for value in pages
        ):
            return False
        offsets = torch.arange(page_size, dtype=torch.int64, device="cpu")
        full = (pages[0][:, None] * page_size + offsets).reshape(-1)
        swa = (pages[1][:, None] * page_size + offsets).reshape(-1)
        if full.numel() != result.numel() or swa.numel() > full.numel():
            return False
        result._l2_cpu_slot_receipt = (weakref.ref(result), version(result), full, swa)
        return True
    except (MemoryError, RuntimeError, TypeError, AttributeError):
        return False


def fence_allocator(allocator):
    state = getattr(allocator, "_l2_page_snapshots", None)
    if state is None:
        return
    stream = getattr(allocator, "_l2_page_snapshot_stream", None)
    state.fence(stream.synchronize if stream is not None else lambda: None)
