"""Host-owned free-page order for static FlexKV restore destinations."""

from collections import deque
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.allocator import cpu_snapshot


@dataclass
class _ReleasedPages:
    device: torch.Tensor
    host: torch.Tensor
    copied: torch.cuda.Event
    last_use: torch.cuda.Event
    generation: int = 0

    def wait(self):
        for event in (self.copied, self.last_use):
            if not event.query():
                event.synchronize()


class RestorePageQueue:
    """Promote release groups in scheduler order, independent of rank clocks."""

    nonblocking = False
    submitted = 0
    completed = 0

    def __init__(self, pool, forward_stream, *, nonblocking=False):
        self.nonblocking = nonblocking
        self.submitted = self.completed = 0
        self.forward_stream = forward_stream
        self.copy_stream = torch.cuda.Stream(device=pool.device)
        self.pending = deque()
        self.pending_count = 0
        forward_stream.synchronize()
        pool.merge_and_sort_free()
        self.active = pool.free_pages.to(device="cpu", dtype=torch.int64, copy=True)

    def seal(self, pool):
        if not pool.staged_pages:
            return
        device = torch.cat(pool.staged_pages)
        host = torch.empty(
            device.numel(), dtype=torch.int64, device="cpu", pin_memory=True
        )
        last_use = self.forward_stream.record_event()
        self.copy_stream.wait_stream(torch.cuda.current_stream(pool.device))
        with torch.cuda.stream(self.copy_stream):
            device.record_stream(self.copy_stream)
            host.copy_(device, non_blocking=True)
            copied = self.copy_stream.record_event()
        self.pending.append(
            _ReleasedPages(device, host, copied, last_use, self.submitted)
        )
        self.pending_count += device.numel()
        pool.staged_pages = []
        pool.num_staged_pages = 0

    def active_head(self, pool, count):
        remaining = pool.free_pages.numel()
        if count < 0 or count > remaining:
            raise RuntimeError("CPU restore allocation exceeds its published free list")
        return self.active.narrow(0, self.active.numel() - remaining, count)

    def refill(self, pool, required):
        remaining = pool.free_pages.numel()
        if remaining >= required:
            return
        if (
            not self.nonblocking
            and required > remaining + self.pending_count + pool.num_staged_pages
        ):
            return
        if self.nonblocking or remaining + self.pending_count < required:
            self.seal(pool)
        pieces = [self.active_head(pool, remaining)]
        promoted = 0
        for group in self.pending:
            if self.nonblocking:
                if group.generation > self.completed:
                    break
                group.copied.synchronize()
            else:
                group.wait()
            pieces.append(group.host)
            promoted += group.host.numel()
            if remaining + promoted >= required:
                break
        if not promoted:
            return
        active = torch.cat(pieces).sort().values
        if self.nonblocking and torch.device(pool.device).type == "cuda":
            active = active.pin_memory()
        device = active.to(pool.device, non_blocking=True)
        self.active, pool.free_pages = active, device
        for _ in range(len(pieces) - 1):
            self.pending.popleft()
        self.pending_count -= promoted

    def record_forward(self, generation):
        if not self.nonblocking:
            return
        if generation <= self.submitted:
            raise RuntimeError("Restore queue forward generation must increase")
        self.submitted = generation

    def complete_forward(self, generation):
        if not self.nonblocking:
            return
        if not 0 <= generation <= self.submitted:
            raise RuntimeError("Invalid completed restore queue generation")
        self.completed = max(self.completed, generation)

    def reset(self, pool):
        self.forward_stream.synchronize()
        self.copy_stream.synchronize()
        torch.cuda.current_stream(pool.device).synchronize()
        self.pending.clear()
        self.pending_count = 0
        self.completed = self.submitted
        self.active = torch.arange(
            1, pool.num_pages + 1, dtype=torch.int64, device="cpu"
        )


@torch.inference_mode(False)
def allocate_swa_tail(allocator, need_size, tail_length):
    ps = allocator.page_size
    full, swa = allocator.full_attn_allocator, allocator.swa_attn_allocator
    nf, ns = need_size // ps, tail_length // ps
    full._cpu_restore_pages.refill(full, nf)
    swa._cpu_restore_pages.refill(swa, ns)
    if nf > full.free_pages.numel() or ns > swa.free_pages.numel():
        return None
    pages = (
        full._cpu_restore_pages.active_head(full, nf),
        swa._cpu_restore_pages.active_head(swa, ns),
    )
    offsets = torch.arange(ps, dtype=torch.int64, device=full.device)
    slots = (full.free_pages[:nf, None] * ps + offsets).reshape(-1)
    tail = (swa.free_pages[:ns, None] * ps + offsets).reshape(-1)
    remaining_full, remaining_swa = full.free_pages[nf:], swa.free_pages[ns:]
    if not cpu_snapshot.attach_receipt(slots, pages, ps):
        raise RuntimeError("Unable to attach CPU restore destination receipt")
    try:
        allocator.clear_full_to_swa_mapping(slots[: need_size - tail_length])
        if tail_length:
            allocator.set_full_to_swa_mapping(slots[-tail_length:], tail)
    except Exception:
        allocator.clear_full_to_swa_mapping(slots)
        raise
    full.free_pages, swa.free_pages = remaining_full, remaining_swa
    slots._flexkv_writable_restore_pages = True
    return slots
