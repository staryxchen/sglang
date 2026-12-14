"""CPU slot provenance for static FlexKV Prefill page pools."""

from __future__ import annotations

import os
import weakref
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from sglang.srt.mem_cache.allocator import cpu_snapshot
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.utils.nvtx_utils import NVTX_SCHEDULER_ENABLED


@dataclass
class _SlotStorage:
    device: weakref.ReferenceType
    host: torch.Tensor
    offset: int


class CpuSlotMetadata:
    """Track CPU indices for contiguous device tensors and request-row views."""

    def __init__(self):
        self._storage: dict[int, _SlotStorage] = {}
        self.upload_stream = None
        self.schedule_stream = None

    def bind(self, device: torch.Tensor, host: torch.Tensor) -> None:
        if device.device.type == "cpu" or not device.numel():
            return
        if (
            not device.is_contiguous()
            or not host.is_contiguous()
            or host.device.type != "cpu"
            or device.shape != host.shape
        ):
            raise RuntimeError("Invalid CPU slot metadata")
        storage = device.untyped_storage()
        key = storage._cdata

        def remove(ref):
            entry = self._storage.get(key)
            if entry is not None and entry.device is ref:
                del self._storage[key]

        self._storage[key] = _SlotStorage(
            weakref.ref(storage, remove), host.view(-1), device.storage_offset()
        )

    def host(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.device.type == "cpu":
            return indices
        if not indices.numel():
            return torch.empty(indices.shape, dtype=indices.dtype, device="cpu")
        storage = indices.untyped_storage()
        entry = self._storage.get(storage._cdata)
        if entry is not None and entry.device() is storage and indices.is_contiguous():
            offset = indices.storage_offset() - entry.offset
            if 0 <= offset <= entry.host.numel() - indices.numel():
                return entry.host.narrow(0, offset, indices.numel()).view(indices.shape)
        raise RuntimeError(
            f"Missing CPU metadata for {indices.numel()} KV slots. "
            "The CPU allocator cannot infer ownership from a device tensor."
        )

    def host_int64(self, indices: torch.Tensor) -> torch.Tensor:
        host = self.host(indices)
        if host.dtype not in (torch.int32, torch.int64):
            raise RuntimeError("CPU KV slot indices must be int32 or int64")
        return host.to(dtype=torch.int64)

    def clone(self, indices: torch.Tensor, *, dtype=None) -> torch.Tensor:
        host = self.host(indices)
        result = indices.to(dtype=dtype or indices.dtype, copy=True)
        self.bind(result, host.to(dtype=dtype or host.dtype, copy=True))
        return result

    def cat(self, chunks: list[torch.Tensor]) -> torch.Tensor:
        if not chunks:
            return torch.cat(chunks)
        first = chunks[0]
        non_empty = [value for value in chunks if value.numel()]
        if all(
            value.dim() == 1
            and value.device == first.device
            and value.layout == torch.strided
            for value in chunks
        ):
            if not non_empty:
                if all(value.dtype == first.dtype for value in chunks):
                    if first.is_contiguous():
                        return first
                    return torch.empty(0, dtype=first.dtype, device=first.device)
            elif len(non_empty) == 1:
                only = non_empty[0]
                self.host(only)
                if (
                    only.is_contiguous()
                    and only.dtype == first.dtype
                    and all(
                        value.dtype == only.dtype
                        or torch.promote_types(only.dtype, value.dtype) == only.dtype
                        for value in chunks
                    )
                ):
                    return only
            elif first.device.type in ("cpu", "cuda"):
                hosts = [self.host(value) for value in non_empty]
                hosts.extend(
                    self.host(value)
                    for value in chunks
                    if not value.numel() and value.dtype != non_empty[0].dtype
                )
                return self.upload(torch.cat(hosts), first.device)
        result = torch.cat(chunks)
        self.bind(result, torch.cat([self.host(value) for value in chunks]))
        return result

    def pad_with_sink(self, indices: torch.Tensor, n: int) -> torch.Tensor:
        if indices.shape[0] >= n:
            self.host(indices)
            return indices
        host = self.host(indices)
        padded = indices.new_zeros((n, *indices.shape[1:]))
        padded[: indices.shape[0]].copy_(indices)
        host_padded = host.new_zeros((n, *host.shape[1:]))
        host_padded[: host.shape[0]].copy_(host)
        self.bind(padded, host_padded)
        return padded

    def upload(self, host: torch.Tensor, device) -> torch.Tensor:
        if torch.device(device).type == "cpu":
            return host
        staging = host if host.is_pinned() else host.pin_memory()
        if (
            self.upload_stream is not None
            and staging.numel() * staging.element_size() >= 16384
            and torch.cuda.current_stream(device) == self.schedule_stream
        ):
            with torch.cuda.stream(self.upload_stream):
                result = staging.to(device, non_blocking=True)
                copied = self.upload_stream.record_event()
            self.schedule_stream.wait_event(copied)
            result.record_stream(self.schedule_stream)
        else:
            result = staging.to(device, non_blocking=True)
        self.bind(result, host)
        return result


class PageReuseTimeline:
    """Fence external writers by logical forward generation, not local clocks."""

    def __init__(self, forward_stream):
        self.forward_stream = forward_stream
        self.generation = 0
        self.completed = 0
        self.events = deque()
        self.ordered_stream = None
        self.ordered_generation = 0

    def record_forward(self):
        event = self.forward_stream.record_event()
        self.events.append(event)
        self.generation += 1
        if len(self.events) > 4:
            while self.events and self.events[0].query():
                self.events.popleft()
                self.completed += 1

    def _event(self, generation):
        if not self.completed < generation <= self.generation:
            raise RuntimeError("Invalid CPU page reuse generation")
        return self.events[generation - self.completed - 1]

    def order_device_writes(self, generation, device):
        if generation <= self.completed or torch.device(device).type == "cpu":
            return
        stream = torch.cuda.current_stream(device)
        if stream == self.forward_stream:
            return
        if stream != self.ordered_stream or generation > self.ordered_generation:
            stream.wait_event(self._event(generation))
            self.ordered_stream = stream
            self.ordered_generation = generation

    def wait_for_restore_write(self, generation):
        if generation <= self.completed:
            return False
        event = self._event(generation)
        waited = not event.query()
        if waited:
            event.synchronize()
        while self.completed < generation:
            self.events.popleft()
            self.completed += 1
        return waited

    def reset(self):
        if self.events:
            self.wait_for_restore_write(self.generation)


class CpuOwnedPagedPool(PagedTokenToKVPoolAllocator):
    """CPU-owned free lists with checked, generation-tagged page lifetimes."""

    def __init__(self, pool, metadata, timeline):
        BaseTokenToKVPoolAllocator.__init__(
            self,
            pool.size,
            pool.page_size,
            pool.dtype,
            pool.device,
            pool._kvcache,
            pool.need_sort,
        )
        self.num_pages = pool.num_pages
        self.capacity = pool.size
        self.debug_mode = pool.debug_mode
        self.use_triton_kernels = pool.use_triton_kernels
        self.metadata = metadata
        self.timeline = timeline
        self.track_forward_use = False
        self.prefer_earlier_releases = (
            os.getenv("FLEXKV_L2_RESTORE_PREFER_EARLY_PAGES", "0") == "1"
        )
        self.prefer_recent_model_pages = (
            self.prefer_earlier_releases
            and os.getenv("FLEXKV_L2_PRESERVE_READY_PAGES", "0") == "1"
        )
        self.clear()

    @property
    def _cpu_kv_slots(self):
        return self.metadata

    def clear(self):
        self.timeline.reset()
        self.free_pages = torch.arange(1, self.num_pages + 1, dtype=torch.int64)
        self.free_group = None
        self.free_page_ids_group = []
        self.staged_pages = []
        self.num_staged_pages = 0
        self.sealed = deque()
        self.sealed_pages = 0
        self.live = np.zeros(self.num_pages + 1, dtype=np.bool_)
        self.last_use = np.zeros(self.num_pages + 1, dtype=np.int64)

    def available_size(self):
        return (
            len(self.free_pages) + self.num_staged_pages + self.sealed_pages
        ) * self.page_size

    def get_all_free_pages(self):
        return torch.cat((self.free_pages, *self.staged_pages, *self.sealed))

    def seal(self):
        if self.staged_pages:
            self.sealed.append(torch.cat(self.staged_pages))
            self.sealed_pages += self.num_staged_pages
            self.staged_pages.clear()
            self.num_staged_pages = 0

    def refill(self, required):
        if required <= len(self.free_pages):
            return
        if required > len(self.free_pages) + self.sealed_pages:
            self.seal()
        groups = [self.free_pages]
        count = len(self.free_pages)
        while count < required and self.sealed:
            head = self.sealed.popleft()
            groups.append(head)
            count += head.numel()
            self.sealed_pages -= head.numel()
        self.free_pages = torch.cat(groups).sort().values

    def merge_and_sort_free(self):
        self.refill(self.available_size() // self.page_size)

    def _take_free(self, count):
        self.refill(count)
        if count < 0 or count > len(self.free_pages):
            raise RuntimeError("CPU page reservation exceeds free capacity")
        pages = self.free_pages[:count]
        self.free_pages = self.free_pages[count:]
        return pages

    def _mark_reserved(self, pages):
        ids = pages.numpy()
        if self.live[ids].any():
            raise RuntimeError("CPU page table attempted to reserve a live page")
        self.live[ids] = True
        return pages, int(self.last_use[ids].max(initial=0))

    def reserve(self, count):
        return self._mark_reserved(self._take_free(count))

    def reserve_for_model(self, count):
        generation = self.timeline.generation
        if not self.prefer_recent_model_pages or not generation or not count:
            return self.reserve(count)
        if count > self.available_size() // self.page_size:
            raise RuntimeError("CPU model page reservation exceeds free capacity")
        self.merge_and_sort_free()
        ids = self.free_pages.numpy()
        order = np.lexsort((ids, -self.last_use[ids]))[:count]
        selected = np.zeros(len(ids), dtype=np.bool_)
        selected[order] = True
        pages = self.free_pages[selected]
        self.free_pages = self.free_pages[~selected]
        return self._mark_reserved(pages)

    def reserve_for_restore(self, count):
        current = self.timeline.generation
        if not self.prefer_earlier_releases or not count or not current:
            return self.reserve(count)
        self.merge_and_sort_free()
        if count > len(self.free_pages):
            raise RuntimeError("CPU page reservation exceeds free capacity")
        ids = self.free_pages.numpy()
        selection = np.zeros(len(ids), dtype=np.bool_)
        selection[np.lexsort((ids, self.last_use[ids]))[:count]] = True
        pages = self.free_pages[selection]
        self.free_pages = self.free_pages[~selection]
        return self._mark_reserved(pages)

    def return_pages(self, pages):
        super().free_page_ids(pages)

    def validate_release(self, pages):
        if pages.device.type != "cpu" or pages.dtype != torch.int64 or pages.ndim != 1:
            raise RuntimeError("CPU page release requires host int64 page IDs")
        ids = pages.numpy()
        if (
            (ids <= 0).any()
            or (ids > self.num_pages).any()
            or len(np.unique(ids)) != len(ids)
            or not self.live[ids].all()
        ):
            raise RuntimeError("CPU page table attempted to free an unowned page")
        return ids

    def validate_free_group(self):
        if self.free_page_ids_group:
            self.validate_release(torch.cat(self.free_page_ids_group))

    def free_group_end(self):
        self.validate_free_group()
        super().free_group_end()

    def _release_page_ids(self, *page_ids):
        pages = torch.cat(page_ids) if len(page_ids) > 1 else page_ids[0].clone()
        ids = self.validate_release(pages)
        self.live[ids] = False
        if not self.track_forward_use:
            self.last_use[ids] = self.timeline.generation
        self.staged_pages.append(pages)
        self.num_staged_pages += len(pages)

    def free(self, indices):
        self.return_pages((self.metadata.host_int64(indices) // self.page_size).unique())

    def free_segment(self, indices, *, start_pos):
        if start_pos % self.page_size:
            raise RuntimeError("CPU free segment is not page aligned")
        self.return_pages(
            self.metadata.host_int64(indices)[:: self.page_size] // self.page_size
        )

    def free_page_aligned_segments(self, segments):
        parts = [
            self.metadata.host_int64(value)[:: self.page_size] // self.page_size
            for value in segments
            if value.numel()
        ]
        if parts:
            self.return_pages(torch.cat(parts))

    @torch.inference_mode(False)
    def alloc(self, num_tokens):
        if num_tokens < 0 or num_tokens % self.page_size:
            raise ValueError("CPU page allocation must be page aligned")
        if num_tokens > self.available_size():
            return None
        pages, generation = self.reserve_for_model(num_tokens // self.page_size)
        self.timeline.order_device_writes(generation, self.device)
        return self.metadata.upload(expand_pages(pages, self.page_size), self.device)

    @torch.inference_mode(False)
    def alloc_extend(self, prefixes, sequences, last_loc, count):
        prefixes, sequences = prefixes.tolist(), sequences.tolist()
        last = self.metadata.host(last_loc).numpy()
        ps = self.page_size
        if (
            not len(prefixes) == len(sequences) == len(last)
            or any(p < 0 or s < p for p, s in zip(prefixes, sequences))
            or sum(s - p for p, s in zip(prefixes, sequences)) != count
        ):
            raise ValueError("Invalid CPU extend lengths")
        for p, s, loc in zip(prefixes, sequences, last):
            if (
                s > p
                and p % ps
                and (
                    loc < ps
                    or loc // ps > self.num_pages
                    or (loc + 1) % ps != p % ps
                    or not self.live[loc // ps]
                )
            ):
                raise RuntimeError("Invalid partial page in CPU extend allocation")
        needed = sum(
            (s + ps - 1) // ps - (p + ps - 1) // ps for p, s in zip(prefixes, sequences)
        )
        if needed * ps > self.available_size():
            return None
        pages, generation = self.reserve_for_model(needed)
        self.timeline.order_device_writes(generation, self.device)
        return self.metadata.upload(
            extend_slots(pages, prefixes, sequences, last, ps), self.device
        )

    def alloc_decode(self, *args, **kwargs):
        raise RuntimeError("CPU page ownership is scoped to Prefill")


def expand_pages(pages, page_size):
    slots = pages.numpy()[:, None] * page_size + np.arange(page_size, dtype=np.int64)
    return torch.from_numpy(slots.reshape(-1))


def extend_slots(pages, prefixes, sequences, last, page_size):
    result = np.empty(sum(s - p for s, p in zip(sequences, prefixes)), dtype=np.int64)
    ids, positions = pages.numpy(), np.arange(page_size, dtype=np.int64)
    page_cursor = offset = 0
    for prefix, sequence, last_slot in zip(prefixes, sequences, last):
        length = sequence - prefix
        partial = min(length, -prefix % page_size)
        if partial:
            if last_slot <= 0 or (last_slot + 1) % page_size != prefix % page_size:
                raise RuntimeError("Invalid partial page in CPU extend allocation")
            result[offset : offset + partial] = last_slot + 1 + positions[:partial]
        new_tokens = length - partial
        new_pages = -(-new_tokens // page_size)
        if new_pages:
            slots = (
                ids[page_cursor : page_cursor + new_pages, None] * page_size + positions
            ).reshape(-1)
            result[offset + partial : offset + length] = slots[:new_tokens]
        offset += length
        page_cursor += new_pages
    if page_cursor != len(pages):
        raise RuntimeError("CPU extend consumed a different number of pages")
    return torch.from_numpy(result)


class CpuOwnedFullPages:
    """FULL-only ownership for encoder-bounded replay."""

    def __init__(self, pool, req_pool, forward_stream):
        self.metadata = CpuSlotMetadata()
        self.timeline = PageReuseTimeline(forward_stream)
        req_pool._cpu_kv_slots = self.metadata
        self.metadata.bind(
            req_pool.req_to_token, torch.empty_like(req_pool.req_to_token, device="cpu")
        )
        self.full = CpuOwnedPagedPool(pool, self.metadata, self.timeline)

    def clear(self):
        self.timeline.reset()
        self.full.clear()

    def record_forward(self):
        self.timeline.record_forward()

    def seal(self):
        self.full.seal()

    @torch.inference_mode(False)
    def reserve_restore(self, count):
        pool = self.full
        if count <= 0 or count % pool.page_size:
            raise ValueError("CPU FULL restore requires whole pages")
        if count > pool.available_size():
            return None
        pages, generation = pool.reserve_for_restore(count // pool.page_size)
        self.timeline.order_device_writes(generation, pool.device)
        result = self.metadata.upload(expand_pages(pages, pool.page_size), pool.device)
        if not cpu_snapshot.attach_receipt(result, (pages, pages[:0]), pool.page_size):
            pool.return_pages(pages)
            raise RuntimeError("Unable to attach the FULL restore destination receipt")
        result._flexkv_writable_restore_pages = True
        result._flexkv_restore_reuse_generation = generation
        return result

    def wait_for_restore_write(self, generation):
        return self.timeline.wait_for_restore_write(generation)


class CpuOwnedSwaPages:
    def __init__(self, allocator, req_pool, forward_stream):
        self.allocator = allocator
        self.metadata = CpuSlotMetadata()
        self.timeline = PageReuseTimeline(forward_stream)
        self.full_to_swa = np.zeros(
            allocator.full_to_swa_index_mapping.numel(), dtype=np.int64
        )
        self.full_to_swa[-1] = -1
        req_pool._cpu_kv_slots = self.metadata
        self.metadata.bind(
            req_pool.req_to_token, torch.empty_like(req_pool.req_to_token, device="cpu")
        )
        self.full = CpuOwnedPagedPool(
            allocator.full_attn_allocator, self.metadata, self.timeline
        )
        self.swa = CpuOwnedPagedPool(
            allocator.swa_attn_allocator, self.metadata, self.timeline
        )
        self.req_pool = req_pool

    def clear(self):
        self.timeline.reset()
        self.full_to_swa[:-1] = 0

    def snapshot_full_pages(self, batch):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        if batch.forward_mode != ForwardMode.EXTEND:
            return None
        rows = batch.req_pool_indices_cpu
        lengths = batch.seq_lens_cpu
        if (
            rows.device.type != "cpu" or lengths.device.type != "cpu"
            or rows.ndim != 1 or lengths.ndim != 1 or rows.numel() != lengths.numel()
            or rows.dtype not in (torch.int32, torch.int64)
            or lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise RuntimeError("FULL page-use snapshot requires authoritative CPU rows and lengths")
        mapping = self.metadata.host(self.req_pool.req_to_token)
        slots = [self.metadata.host_int64(batch.out_cache_loc).reshape(-1)]
        for row, length in zip(rows.tolist(), lengths.tolist()):
            if not 0 <= row < mapping.shape[0] or not 0 <= length <= mapping.shape[1]:
                raise RuntimeError("FULL page-use snapshot has invalid request extent")
            slots.append(mapping[row, :length:self.allocator.page_size].long())
        ids = torch.cat(slots).numpy()
        if (ids < 0).any() or (ids >= (self.full.num_pages + 1) * self.allocator.page_size).any():
            raise RuntimeError("FULL page-use snapshot has invalid slot IDs")
        pages = np.unique(ids // self.allocator.page_size)
        pages = pages[pages > 0].copy()
        if not self.full.live[pages].all():
            raise RuntimeError("FULL page-use snapshot references an unowned page")
        return pages

    def record_forward(self, full_pages=None):
        if self.full.track_forward_use:
            pages = np.flatnonzero(self.full.live) if full_pages is None else full_pages
            if not self.full.live[pages].all():
                raise RuntimeError("FULL page-use snapshot lost ownership before forward completed")
        self.timeline.record_forward()
        if self.full.track_forward_use:
            self.full.last_use[pages] = self.timeline.generation

    def seal(self):
        self.full.seal()
        self.swa.seal()

    def _reserve(self, num_full, num_swa, *, external_write=False):
        ps = self.allocator.page_size
        if (
            num_full * ps > self.full.available_size()
            or num_swa * ps > self.swa.available_size()
        ):
            return None
        reserve_full = (
            self.full.reserve_for_restore
            if external_write
            else self.full.reserve_for_model
        )
        reserve_swa = (
            self.swa.reserve_for_restore
            if external_write
            else self.swa.reserve_for_model
        )
        full, full_age = reserve_full(num_full)
        try:
            swa, swa_age = reserve_swa(num_swa)
        except Exception:
            self.full.return_pages(full)
            raise
        generation = max(full_age, swa_age)
        if external_write and NVTX_SCHEDULER_ENABLED and torch.device(self.full.device).type == "cuda":
            torch.cuda.nvtx.mark(
                f"restore.pages full_age={full_age} swa_age={swa_age} "
                f"current={self.timeline.generation} full_pages={num_full} swa_pages={num_swa}"
            )
        self.timeline.order_device_writes(generation, self.full.device)
        return full, swa, generation

    @torch.inference_mode(False)
    def alloc_extend(self, prefixes, sequences, last_loc, count):
        prefix, sequence = prefixes.tolist(), sequences.tolist()
        last = self.metadata.host(last_loc).numpy()
        ps = self.allocator.page_size
        if (
            not len(prefix) == len(sequence) == len(last)
            or any(p < 0 or s < p for p, s in zip(prefix, sequence))
            or sum(s - p for p, s in zip(prefix, sequence)) != count
        ):
            raise RuntimeError("Invalid CPU extend lengths")
        if (last < -1).any() or (last >= len(self.full_to_swa)).any():
            raise RuntimeError("Invalid CPU FULL last slot")
        swa_last = self.full_to_swa[last]
        for p, s, full_loc, swa_loc in zip(prefix, sequence, last, swa_last):
            if (
                s > p
                and p % ps
                and (
                    full_loc < ps
                    or swa_loc < ps
                    or full_loc // ps > self.full.num_pages
                    or swa_loc // ps > self.swa.num_pages
                    or (full_loc + 1) % ps != p % ps
                    or (swa_loc + 1) % ps != p % ps
                    or not self.full.live[full_loc // ps]
                    or not self.swa.live[swa_loc // ps]
                )
            ):
                raise RuntimeError(
                    "CPU extend partial page has no matching FULL/SWA pair"
                )
        pages = sum(
            (s + ps - 1) // ps - (p + ps - 1) // ps for p, s in zip(prefix, sequence)
        )
        reserved = self._reserve(pages, pages)
        if reserved is None:
            return None
        full_pages, swa_pages, _ = reserved
        full = self.metadata.upload(
            extend_slots(full_pages, prefix, sequence, last, ps), self.full.device
        )
        swa = self.metadata.upload(
            extend_slots(swa_pages, prefix, sequence, swa_last, ps), self.swa.device
        )
        self.allocator.set_full_to_swa_mapping(full, swa)
        return full

    @torch.inference_mode(False)
    def reserve_restore(self, count, swa_tail):
        ps = self.allocator.page_size
        if count <= 0 or count % ps or swa_tail % ps or not 0 <= swa_tail <= count:
            raise ValueError("CPU FlexKV restore requires page-aligned FULL/SWA ranges")
        reserved = self._reserve(count // ps, swa_tail // ps, external_write=True)
        if reserved is None:
            return None
        full_pages, swa_pages, generation = reserved
        full = self.metadata.upload(expand_pages(full_pages, ps), self.full.device)
        swa = self.metadata.upload(expand_pages(swa_pages, ps), self.swa.device)
        self.allocator.clear_full_to_swa_mapping(full[: count - swa_tail])
        if swa_tail:
            self.allocator.set_full_to_swa_mapping(full[-swa_tail:], swa)
        if not cpu_snapshot.attach_receipt(full, (full_pages, swa_pages), ps):
            self.allocator.clear_full_to_swa_mapping(full)
            self.full.return_pages(full_pages)
            self.swa.return_pages(swa_pages)
            raise RuntimeError(
                "Unable to attach CPU destination metadata to FlexKV restore"
            )
        full._flexkv_writable_restore_pages = True
        full._flexkv_restore_reuse_generation = generation
        return full

    def set_mapping(self, full, swa):
        self.full_to_swa[self.metadata.host(full).numpy()] = self.metadata.host(
            swa
        ).numpy()

    def clear_mapping(self, full):
        self.full_to_swa[self.metadata.host(full).numpy()] = 0

    def host_swa_mapping(self, full):
        return torch.from_numpy(self.full_to_swa[self.metadata.host(full).numpy()])

    def translate(self, full, translated):
        self.metadata.bind(translated, self.host_swa_mapping(full))
        return translated

    def free_swa(self, indices, *, segmented):
        ps = self.allocator.page_size
        host = self.metadata.host_int64(indices).numpy()
        full_pages = host[::ps] // ps if segmented else np.unique(host // ps)
        self.full.validate_release(torch.from_numpy(full_pages))
        slots = (full_pages[:, None] * ps + np.arange(ps)).reshape(-1)
        mapped = self.full_to_swa[slots]
        peers = np.unique(mapped[mapped > 0] // ps)
        if len(peers):
            pages = torch.from_numpy(peers)
            self.swa.validate_release(pages)
            self.allocator.clear_full_to_swa_mapping(
                self.metadata.upload(torch.from_numpy(slots), self.full.device)
            )
            self.swa.return_pages(pages)

    def validate_segments(self, segments, *, release_full=False):
        ps = self.allocator.page_size
        parts = [
            self.metadata.host_int64(indices)[::ps] // ps
            for indices in segments
            if indices.numel()
        ]
        if not parts:
            return
        full_pages = torch.cat(parts)
        self.full.validate_release(full_pages)
        slots = expand_pages(full_pages, ps).numpy()
        mapped = self.full_to_swa[slots].reshape(-1, ps)
        live = mapped > 0
        if not np.array_equal(live.all(axis=1), live.any(axis=1)):
            raise RuntimeError("CPU segment release has a partially mapped SWA page")
        peers = torch.from_numpy(mapped[live.all(axis=1), 0] // ps)
        if len(peers):
            self.swa.validate_release(peers)
        if release_full:
            pending = self.full.free_page_ids_group
            if pending:
                self.full.validate_release(torch.cat([*pending, full_pages]))
        pending = self.swa.free_page_ids_group
        if pending and len(peers):
            self.swa.validate_release(torch.cat([*pending, peers]))

    def check_swa_released(self, indices):
        ps = self.allocator.page_size
        full_pages = (self.metadata.host_int64(indices) // ps).unique()
        self.full.validate_release(full_pages)
        slots = expand_pages(full_pages, ps).numpy()
        if self.full_to_swa[slots].any():
            raise RuntimeError("CPU FULL release still owns an SWA peer")

    def wait_for_restore_write(self, generation):
        return self.timeline.wait_for_restore_write(generation)


def clone_kv_slots(indices, owner, *, dtype=None):
    metadata = getattr(owner, "_cpu_kv_slots", None)
    if metadata is not None:
        return metadata.clone(indices, dtype=dtype)
    return indices.to(dtype=dtype or indices.dtype, copy=True)


def concat_kv_slots(chunks, owner):
    metadata = getattr(owner, "_cpu_kv_slots", None)
    return metadata.cat(chunks) if metadata is not None else torch.cat(chunks)
