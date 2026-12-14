"""CPU-only lifecycle and platform gates for FlexKV restore ownership."""

import ast
import logging
import os
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.mem_cache.allocator import cpu_snapshot
from sglang.srt.mem_cache.allocator.cpu_owned_pages import (
    CpuOwnedFullPages,
    CpuOwnedSwaPages,
    CpuSlotMetadata,
    PageReuseTimeline,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Event:
    def __init__(self, ready=False):
        self.ready = ready
        self.waits = 0

    def query(self):
        return self.ready

    def synchronize(self):
        self.waits += 1
        self.ready = True


class _Stream:
    def __init__(self):
        self.events = []

    def record_event(self):
        event = _Event()
        self.events.append(event)
        return event


def _full():
    allocator = PagedTokenToKVPoolAllocator(32, 4, torch.float16, "cpu", None, True)
    rows = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
    stream = _Stream()
    owner = CpuOwnedFullPages(allocator, rows, stream)
    allocator._cpu_owned_pages = owner
    return allocator, owner, stream


def _swa(owned=True, device="cpu"):
    rows = ReqToTokenPool(4, 64, device, enable_memory_saver=False)
    pool = SWAKVPool(
        size=32,
        size_swa=32,
        page_size=4,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device=device,
    )
    allocator = SWATokenToKVPoolAllocator(
        32,
        32,
        4,
        torch.bfloat16,
        device,
        pool,
        True,
        rows,
    )
    stream = _Stream() if device == "cpu" else torch.cuda.current_stream()
    if not owned:
        return allocator, None, stream
    owner = CpuOwnedSwaPages(allocator, rows, stream)
    allocator.full_attn_allocator, allocator.swa_attn_allocator = owner.full, owner.swa
    allocator._cpu_owned_pages = owner
    return allocator, owner, stream


@pytest.mark.parametrize("release", ["set", "segment", "page_ids", "batch", "group"])
def test_full_owned_release_receipt_reuse_and_resize(release):
    allocator, owner, stream = _full()
    slots = allocator.alloc(12)
    owner.record_forward()
    if release == "set":
        allocator.free(slots)
    elif release == "segment":
        allocator.free_segment(slots, start_pos=0)
    elif release == "page_ids":
        allocator.free_page_ids(slots[::4] // 4)
    elif release == "batch":
        allocator.free_page_aligned_segments([slots[:4], slots[4:]])
    else:
        allocator.free_group_begin()
        allocator.free_segment(slots[:4], start_pos=0)
        allocator.free(slots[4:])
        assert allocator.available_size() == 20
        allocator.free_group_end()
    assert allocator.available_size() == 32
    allocator.seal_cpu_restore_frees()
    restored = allocator.alloc_aligned_restore(32)
    reference, version, full, swa = restored._l2_cpu_slot_receipt
    assert reference() is restored
    assert version == restored._version
    assert torch.equal(full, restored)
    assert swa.numel() == 0
    assert restored._flexkv_writable_restore_pages
    assert restored._flexkv_restore_reuse_generation == 1
    assert stream.events[0].waits == 0
    assert owner.wait_for_restore_write(1)
    assert stream.events[0].waits == 1
    owner.record_forward()
    allocator.resize(SimpleNamespace(max_total_num_tokens=16))
    assert stream.events[1].waits == 1
    assert owner.timeline.generation == owner.timeline.completed == 2
    assert allocator.available_size() == 16
    again = allocator.alloc_aligned_restore(16)
    assert again._flexkv_restore_reuse_generation == 0
    allocator.free(again)
    assert allocator.available_size() == 16


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_swa_owned_tombstones_dual_pool_release_and_generation(group, batch):
    allocator, owner, stream = _swa()
    full = allocator.alloc_aligned_swa_tail(16, 8)
    assert torch.equal(
        allocator.translate_loc_from_full_to_swa(full[:8]),
        torch.zeros(8, dtype=torch.int64),
    )
    assert bool((allocator.translate_loc_from_full_to_swa(full[8:]) > 0).all())
    receipt = full._l2_cpu_slot_receipt
    assert receipt[0]() is full
    assert torch.equal(receipt[2], full)
    assert receipt[3].numel() == 8
    owner.record_forward()
    if group:
        allocator.free_group_begin()
    allocator.free_full_segment(full[:8], start_pos=0)
    if batch:
        allocator.free_page_aligned_segments([full[8:12], full[12:]])
    else:
        allocator.free_segment(full[8:], start_pos=8)
    if group:
        assert allocator.full_available_size() == 16
        allocator.free_group_end()
    assert allocator.full_available_size() == allocator.swa_available_size() == 32
    allocator.seal_cpu_restore_frees()
    restored = allocator.alloc_aligned_swa_tail(32, 4)
    assert restored._flexkv_restore_reuse_generation == 1
    owner.wait_for_restore_write(1)
    assert stream.events[0].waits == 1
    owner.record_forward()
    allocator.clear()
    assert stream.events[1].waits == 1
    assert allocator.full_available_size() == allocator.swa_available_size() == 32
    assert not owner.full_to_swa[:-1].any()


def test_swa_owned_partial_extend_prechecks_both_pools():
    allocator, owner, _ = _swa()
    full = allocator.alloc_extend(
        torch.tensor([0]),
        torch.tensor([0]),
        torch.tensor([3]),
        torch.tensor([3]),
        torch.tensor([-1]),
        3,
    )
    grown = allocator.alloc_extend(
        torch.tensor([3]),
        torch.tensor([3]),
        torch.tensor([6]),
        torch.tensor([6]),
        full[-1:],
        3,
    )
    assert grown[0] == full[-1] + 1
    joined = torch.cat((full, grown))
    assert bool((allocator.translate_loc_from_full_to_swa(joined) > 0).all())
    available = (allocator.full_available_size(), allocator.swa_available_size())
    allocator.clear_full_to_swa_mapping(joined[-1:])
    with pytest.raises(RuntimeError, match="no matching FULL/SWA pair"):
        allocator.alloc_extend(
            torch.tensor([6]),
            torch.tensor([6]),
            torch.tensor([7]),
            torch.tensor([7]),
            joined[-1:],
            1,
        )
    assert (
        allocator.full_available_size(),
        allocator.swa_available_size(),
    ) == available
    allocator.clear()
    assert allocator.full_available_size() == allocator.swa_available_size() == 32


def test_owned_decode_and_duplicate_release_fail_closed():
    allocator, _, _ = _full()
    full = allocator.alloc(4)
    with pytest.raises(RuntimeError, match="scoped to Prefill"):
        allocator.alloc_decode(torch.tensor([5]), torch.tensor([5]), full[-1:])
    allocator.free(full)
    with pytest.raises(RuntimeError, match="unowned page"):
        allocator.free(full)
    assert allocator.available_size() == 32


def test_receipt_has_independent_cpu_snapshot_and_rejects_inference_tensor():
    result = torch.arange(4, 8, dtype=torch.int64)
    pages = torch.tensor([1], dtype=torch.int64)
    assert cpu_snapshot.attach_receipt(result, (pages, pages[:0]), 4)
    pages.fill_(7)
    assert result._l2_cpu_slot_receipt[2].tolist() == [4, 5, 6, 7]
    with torch.inference_mode():
        unversioned = torch.arange(4, dtype=torch.int64)
    assert not cpu_snapshot.attach_receipt(unversioned, (pages, pages[:0]), 4)


@pytest.mark.parametrize("kind", ["full", "swa"])
def test_cpu_owned_platform_gate_never_enables_on_nvidia_or_cpu(kind, monkeypatch):
    allocator, _, _ = _full() if kind == "full" else _swa(owned=False)
    allocator._cpu_owned_pages = None
    rows = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr("sglang.srt.mem_cache.allocator.paged._is_hip", False)
    assert not allocator.enable_cpu_owned_pages(_Stream(), rows)
    assert not allocator.enable_cpu_restore_pages(_Stream())
    assert allocator._cpu_owned_pages is None


@pytest.mark.parametrize("kind", ["full", "swa"])
@pytest.mark.parametrize(
    "rejected",
    [
        "capability",
        "unsorted",
        "busy_rows",
        "used_pool",
        "active_queue",
        "free_group",
        "unit_pages",
        "request_subclass",
        "pool_subclass",
    ],
)
def test_cpu_owned_static_activation_rejects_incompatible_state(
    kind, rejected, monkeypatch
):
    allocator, _, _ = _full() if kind == "full" else _swa(owned=False)
    allocator._cpu_owned_pages = None
    rows = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
    pools = (
        [allocator]
        if kind == "full"
        else [allocator.full_attn_allocator, allocator.swa_attn_allocator]
    )
    platform = SimpleNamespace(
        capabilities=SimpleNamespace(supports_triton=rejected != "capability")
    )
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr("sglang.srt.mem_cache.allocator.paged._is_hip", True)
    monkeypatch.setattr(
        "sglang.srt.mem_cache.allocator.paged.current_platform", platform
    )
    monkeypatch.setattr("sglang.srt.mem_cache.allocator.swa.current_platform", platform)
    for pool in pools:
        pool.device = "cuda"
    if rejected == "unsorted":
        pools[0].need_sort = False
    elif rejected == "busy_rows":
        monkeypatch.setattr(rows, "available_size", lambda: rows.size - 1)
    elif rejected == "used_pool":
        pools[0].free_pages = pools[0].free_pages[1:]
    elif rejected == "active_queue":
        pools[0]._cpu_restore_pages = object()
    elif rejected == "free_group":
        pools[0].free_group_begin()
    elif rejected == "unit_pages":
        allocator.page_size = 1
    elif rejected == "request_subclass":
        rows.__class__ = type("OtherRows", (ReqToTokenPool,), {})
    elif rejected == "pool_subclass":
        pools[0].__class__ = type("OtherPages", (PagedTokenToKVPoolAllocator,), {})
    assert not allocator.enable_cpu_owned_pages(_Stream(), rows)
    assert allocator._cpu_owned_pages is None
    assert getattr(rows, "_cpu_kv_slots", None) is None


@pytest.mark.parametrize("kind", ["full", "swa"])
def test_restore_receipt_failure_returns_all_reserved_pages(kind, monkeypatch):
    allocator, owner, _ = _full() if kind == "full" else _swa()
    monkeypatch.setattr(cpu_snapshot, "attach_receipt", lambda *_: False)
    with pytest.raises(RuntimeError, match="attach"):
        if kind == "full":
            allocator.alloc_aligned_restore(12)
        else:
            allocator.alloc_aligned_swa_tail(12, 4)
    assert owner.full.available_size() == 32
    assert not owner.full.live.any()
    if kind == "swa":
        assert owner.swa.available_size() == 32
        assert not owner.swa.live.any()
        assert not owner.full_to_swa[:-1].any()


def test_full_release_requires_retiring_swa_peer_before_capacity_change():
    allocator, _, _ = _swa()
    full = allocator.alloc_aligned_swa_tail(8, 4)
    with pytest.raises(RuntimeError, match="still owns an SWA peer"):
        allocator.free_full(full)
    assert allocator.full_available_size() == 24
    assert allocator.swa_available_size() == 28
    allocator.free(full)
    assert allocator.full_available_size() == allocator.swa_available_size() == 32


@pytest.mark.parametrize("already_ready", [False, True])
def test_restore_queue_promotes_fifo_independent_of_rank_event_readiness(already_ready):
    from collections import deque

    from sglang.srt.mem_cache.allocator.restore_page_queue import (
        RestorePageQueue,
        _ReleasedPages,
    )

    allocator = PagedTokenToKVPoolAllocator(8, 4, torch.float16, "cpu", None, True)
    allocator.alloc(8)
    queue = RestorePageQueue.__new__(RestorePageQueue)
    queue.active = torch.tensor([1, 2], dtype=torch.int64)
    groups = []
    for page in (2, 1):
        pages = torch.tensor([page], dtype=torch.int64)
        groups.append(
            _ReleasedPages(
                pages, pages.clone(), _Event(already_ready), _Event(already_ready)
            )
        )
    queue.pending = deque(groups)
    queue.pending_count = 2
    allocator._cpu_restore_pages = queue
    assert allocator.available_size() == 8
    first = allocator.alloc_aligned_restore(4)
    assert first.tolist() == [8, 9, 10, 11]
    assert queue.pending_count == 1
    assert groups[0].copied.ready and groups[0].last_use.ready
    second = allocator.alloc_aligned_restore(4)
    assert second.tolist() == [4, 5, 6, 7]
    assert queue.pending_count == 0
    assert allocator.available_size() == 0
    assert torch.equal(first._l2_cpu_slot_receipt[2], first)
    assert torch.equal(second._l2_cpu_slot_receipt[2], second)


def test_model_reuses_recent_pages_preserving_old_restore_destinations(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_RESTORE_PREFER_EARLY_PAGES", "1")
    monkeypatch.setenv("FLEXKV_L2_PRESERVE_READY_PAGES", "1")
    allocator, owner, _ = _full()
    allocator.alloc(32)
    owner.record_forward()
    allocator.free_page_ids(torch.tensor([7, 8]))
    owner.record_forward()
    allocator.free_page_ids(torch.tensor([1, 2]))
    model, age = owner.full.reserve_for_model(2)
    assert model.tolist() == [1, 2] and age == 2
    restored, age = owner.full.reserve_for_restore(2)
    assert restored.tolist() == [7, 8] and age == 1
    assert allocator.available_size() == 0


@pytest.mark.parametrize("merged", [False, True])
def test_model_preserves_old_pages_across_mixed_and_merged_free_groups(merged, monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_RESTORE_PREFER_EARLY_PAGES", "1")
    monkeypatch.setenv("FLEXKV_L2_PRESERVE_READY_PAGES", "1")
    allocator, owner, stream = _full()
    allocator.alloc(32)
    owner.record_forward()
    allocator.free_page_ids(torch.tensor([1, 2, 7, 8]))
    owner.record_forward()
    allocator.free_page_ids(torch.tensor([3, 4, 5, 6]))
    if merged:
        owner.full.merge_and_sort_free()
    model, age = owner.full.reserve_for_model(3)
    assert model.tolist() == [3, 4, 5] and age == 2
    restored, age = owner.full.reserve_for_restore(3)
    assert restored.tolist() == [1, 2, 7] and age == 1
    assert allocator.available_size() == 8
    assert not any(event.waits for event in stream.events)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("fallback", [False, True])
def test_full_use_tracking_retains_actual_generation_and_safe_fallback(device, fallback):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    allocator, owner, _ = _swa(device=device)
    owner.full.track_forward_use = True
    slots = allocator.alloc_aligned_swa_tail(16, 16)
    rows = owner.metadata.host(owner.req_pool.req_to_token)
    rows[0, :8] = owner.metadata.host(slots[:8]).to(rows.dtype)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND,
                            req_pool_indices_cpu=torch.tensor([0]), seq_lens_cpu=torch.tensor([8]),
                            out_cache_loc=slots[7:9])
    pages = owner.snapshot_full_pages(batch)
    assert pages.tolist() == [1, 2, 3]
    owner.record_forward(pages)
    batch.seq_lens_cpu = torch.tensor([4])
    batch.out_cache_loc = slots[:4]
    snapshot = owner.snapshot_full_pages(batch)
    if fallback:
        batch.forward_mode = ForwardMode.IDLE
        snapshot = owner.snapshot_full_pages(batch)
        assert snapshot is None
    owner.record_forward(snapshot)
    allocator.free_page_aligned_segments([slots])
    assert owner.full.last_use[1:5].tolist() == ([2, 2, 2, 2] if fallback else [2, 1, 1, 0])
    assert owner.swa.last_use[1:5].tolist() == [2, 2, 2, 2]
    assert owner.timeline.generation == 2
    assert allocator.full_available_size() == allocator.swa_available_size() == 32
    assert pages.tolist() == [1, 2, 3]
    with pytest.raises(RuntimeError, match="unowned"):
        owner.snapshot_full_pages(SimpleNamespace(forward_mode=ForwardMode.EXTEND,
            req_pool_indices_cpu=torch.tensor([0]), seq_lens_cpu=torch.tensor([4]), out_cache_loc=slots[:4]))


def test_full_tracking_skips_unused_pages_but_waits_for_used_pages(monkeypatch):
    import numpy as np

    monkeypatch.setenv("FLEXKV_L2_RESTORE_PREFER_EARLY_PAGES", "1")
    allocator, owner, stream = _swa()
    owner.full.track_forward_use = True
    slots = allocator.alloc_aligned_swa_tail(32, 32)
    owner.record_forward(np.array([1, 2]))
    owner.record_forward(np.array([2]))
    allocator.free_page_aligned_segments([slots])
    unused = owner.reserve_restore(24, 0)
    assert unused._flexkv_restore_reuse_generation == 0
    assert not owner.wait_for_restore_write(0)
    assert not any(event.waits for event in stream.events)
    used = owner.reserve_restore(8, 0)
    assert used._flexkv_restore_reuse_generation == 2
    assert owner.wait_for_restore_write(2)
    assert stream.events[1].waits == 1
    allocator.free_page_aligned_segments([unused, used])
    assert owner.full.available_size() == owner.swa.available_size() == 32


@pytest.mark.parametrize("error", ["row", "length", "slot", "unknown", "dtype"])
def test_full_use_snapshot_rejects_unknown_or_invalid_metadata(error):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    allocator, owner, _ = _swa()
    slots = allocator.alloc_aligned_swa_tail(8, 8)
    owner.metadata.host(owner.req_pool.req_to_token)[0, :8] = slots.to(torch.int32)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND,
        req_pool_indices_cpu=torch.tensor([0]), seq_lens_cpu=torch.tensor([8]), out_cache_loc=slots)
    if error == "row": batch.req_pool_indices_cpu = torch.tensor([-1])
    if error == "length": batch.seq_lens_cpu = torch.tensor([100])
    if error == "slot": batch.out_cache_loc = torch.tensor([-1])
    if error == "dtype": batch.seq_lens_cpu = torch.tensor([8.0])
    if error == "unknown":
        owner.req_pool.req_to_token = owner.req_pool.req_to_token.clone()
        with patch.object(owner.metadata, "host", side_effect=RuntimeError("Missing CPU metadata")):
            with pytest.raises(RuntimeError): owner.snapshot_full_pages(batch)
        return
    with pytest.raises(RuntimeError): owner.snapshot_full_pages(batch)
    assert owner.timeline.generation == 0


def test_restore_exhaustion_keeps_latest_generation_fence(monkeypatch):
    monkeypatch.setenv("FLEXKV_L2_RESTORE_PREFER_EARLY_PAGES", "1")
    allocator, owner, stream = _full()
    slots = allocator.alloc(32)
    owner.record_forward()
    allocator.free(slots)
    restored = owner.reserve_restore(32)
    assert restored._flexkv_restore_reuse_generation == 1
    assert owner.wait_for_restore_write(1)
    assert stream.events[0].waits == 1
    assert allocator.available_size() == 0


def test_timeline_reset_is_monotonic_and_does_not_retire_failed_wait():
    stream = _Stream()
    timeline = PageReuseTimeline(stream)
    timeline.record_forward()
    stream.events[0].synchronize = lambda: (_ for _ in ()).throw(
        RuntimeError("wait failed")
    )
    with pytest.raises(RuntimeError, match="wait failed"):
        timeline.reset()
    assert timeline.completed == 0
    assert len(timeline.events) == 1
    stream.events[0].synchronize = lambda: setattr(stream.events[0], "ready", True)
    timeline.reset()
    timeline.record_forward()
    assert timeline.generation == 2
    assert timeline.completed == 1


@pytest.mark.parametrize("kind", ["full", "swa"])
def test_fake_hip_static_owner_activation_is_not_permanently_disabled(
    kind, monkeypatch
):
    allocator, _, _ = _full() if kind == "full" else _swa(owned=False)
    allocator._cpu_owned_pages = None
    rows = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
    pools = (
        [allocator]
        if kind == "full"
        else [allocator.full_attn_allocator, allocator.swa_attn_allocator]
    )
    platform = SimpleNamespace(capabilities=SimpleNamespace(supports_triton=True))
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(
        "sglang.srt.mem_cache.allocator.paged.current_platform", platform
    )
    monkeypatch.setattr("sglang.srt.mem_cache.allocator.swa.current_platform", platform)
    for pool in pools:
        pool.device = "cuda"
    assert allocator.enable_cpu_owned_pages(_Stream(), rows)
    assert allocator._cpu_owned_pages is not None
    assert rows._cpu_kv_slots is allocator._cpu_owned_pages.metadata


def test_full_page_release_snapshots_caller_page_id_alias():
    allocator, owner, _ = _full()
    slots = allocator.alloc(8)
    pages = slots[::4] // 4
    allocator.free_page_ids(pages)
    pages.fill_(7)
    allocator.merge_and_sort_free()
    assert owner.full.get_all_free_pages().tolist() == list(range(1, 9))
    assert allocator.alloc(32).tolist() == list(range(4, 36))


def test_full_release_checks_peer_in_entire_page_not_only_input_slots():
    allocator, owner, _ = _swa()
    full = allocator.alloc_aligned_swa_tail(4, 4)
    allocator.clear_full_to_swa_mapping(full[:1])
    with pytest.raises(RuntimeError, match="still owns an SWA peer"):
        allocator.free_full(full[:1])
    assert owner.full.available_size() == owner.swa.available_size() == 28
    allocator.free(full)
    assert owner.full.available_size() == owner.swa.available_size() == 32


@pytest.mark.parametrize("kind", ["full", "swa"])
def test_failed_duplicate_free_group_does_not_partially_publish_capacity(kind):
    allocator, owner, _ = _full() if kind == "full" else _swa()
    slots = (
        allocator.alloc(4) if kind == "full" else allocator.alloc_aligned_swa_tail(4, 4)
    )
    allocator.free_group_begin()
    allocator.free(slots)
    allocator.free(slots)
    with pytest.raises(RuntimeError, match="unowned page"):
        allocator.free_group_end()
    assert owner.full.available_size() == 28
    assert owner.full.live[1]
    if kind == "swa":
        assert owner.swa.available_size() == 28
        assert owner.swa.live[1]
    allocator.clear()
    assert owner.full.available_size() == 32


@pytest.mark.parametrize("kind", ["full", "swa"])
def test_owned_resize_rejects_both_physical_bounds_before_mutation(kind):
    allocator, owner, _ = _full() if kind == "full" else _swa()
    configs = (
        [
            SimpleNamespace(max_total_num_tokens=36),
            SimpleNamespace(max_total_num_tokens=-4),
        ]
        if kind == "full"
        else [
            SimpleNamespace(full_max_total_num_tokens=36, swa_max_total_num_tokens=32),
            SimpleNamespace(full_max_total_num_tokens=32, swa_max_total_num_tokens=36),
            SimpleNamespace(full_max_total_num_tokens=-4, swa_max_total_num_tokens=32),
        ]
    )
    for config in configs:
        with pytest.raises(ValueError, match="physical"):
            allocator.resize(config)
        assert owner.full.size == owner.full.available_size() == 32
        if kind == "swa":
            assert owner.swa.size == owner.swa.available_size() == 32
    if kind == "swa":
        allocator.resize(
            SimpleNamespace(full_max_total_num_tokens=16, swa_max_total_num_tokens=8)
        )
        assert owner.full.available_size() == 16
        assert owner.swa.available_size() == 8
        assert not owner.full_to_swa[:-1].any()


def test_swa_restore_receipt_waits_latest_generation_across_both_pools():
    allocator, owner, stream = _swa()
    full = allocator.alloc_aligned_swa_tail(8, 8)
    owner.record_forward()
    allocator.free_swa(full)
    owner.record_forward()
    allocator.free_full(full)
    allocator.seal_cpu_restore_frees()
    restored = allocator.alloc_aligned_swa_tail(32, 32)
    assert restored._flexkv_restore_reuse_generation == 2
    assert owner.wait_for_restore_write(2)
    assert stream.events[1].waits == 1
    assert owner.timeline.completed == 2


def test_generation_fence_orders_device_writes_once_per_stream(monkeypatch):
    forward = _Stream()
    timeline = PageReuseTimeline(forward)
    timeline.record_forward()
    external = SimpleNamespace(wait_event=Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: external)
    timeline.order_device_writes(1, "cuda")
    timeline.order_device_writes(1, "cuda")
    external.wait_event.assert_called_once_with(forward.events[0])
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: forward)
    timeline.order_device_writes(1, "cuda")
    assert forward.events[0].waits == 0


def test_failed_forward_event_does_not_advance_generation():
    stream = _Stream()
    timeline = PageReuseTimeline(stream)
    stream.record_event = Mock(side_effect=RuntimeError("record failed"))
    with pytest.raises(RuntimeError, match="record failed"):
        timeline.record_forward()
    assert timeline.generation == 0
    assert not timeline.events


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("release", ["set", "segment", "batch", "group", "dead_prefix"])
def test_owned_release_accepts_real_int32_request_row(device, release):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from sglang.srt.mem_cache.common import free_kv_row_segments

    allocator, owner, _ = _swa(device=device)
    slots = allocator.alloc_aligned_swa_tail(8, 8)
    row = owner.metadata.upload(owner.metadata.host(slots).to(torch.int32), device)
    assert row.dtype == torch.int32
    if release == "set":
        allocator.free(row)
    elif release == "batch":
        allocator.free_page_aligned_segments([row[:4], row[4:]])
    else:
        if release == "group":
            allocator.free_group_begin()
        if release == "dead_prefix":
            allocator.free_swa_segment(row[:4], start_pos=0)
        free_kv_row_segments(
            allocator, [(row, 0)],
            swa_evicted_seqlen=4 if release == "dead_prefix" else 0,
        )
        if release == "group":
            allocator.free_group_end()
    assert owner.full.available_size() == owner.swa.available_size() == 32
    assert not owner.full.live.any() and not owner.swa.live.any()
    with pytest.raises(RuntimeError, match="unowned page"):
        allocator.free(row)
    with pytest.raises(RuntimeError, match="int32 or int64"):
        owner.metadata.host_int64(torch.tensor([4.0]))


@pytest.mark.parametrize("release_full", [False, True])
def test_swa_batch_release_rejects_duplicates_before_mutation(release_full):
    allocator, owner, _ = _swa()
    slots = allocator.alloc_aligned_swa_tail(8, 8)
    mapping = owner.full_to_swa.copy()
    release = allocator.free_page_aligned_segments if release_full else allocator.free_swa_page_aligned_segments
    with pytest.raises(RuntimeError, match="unowned page"):
        release([slots[:4], slots[:4]])
    assert owner.full.available_size() == owner.swa.available_size() == 24
    assert (mapping == owner.full_to_swa).all()
    assert owner.full.live[1:3].all() and owner.swa.live[1:3].all()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("full_first", [False, True])
@pytest.mark.parametrize("grouped", [False, True])
def test_cache_component_drain_releases_swa_before_full(device, full_first, grouped):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
    from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    allocator, owner, _ = _swa(device=device)
    full = allocator.alloc_aligned_swa_tail(8, 8)
    cache = object.__new__(UnifiedRadixCache)
    cache.token_to_kv_pool_allocator = allocator
    cache.is_swa_enabled = True
    full_component = object.__new__(FullComponent)
    swa_component = object.__new__(SWAComponent)
    full_component.cache = swa_component.cache = cache
    cache.components = {ComponentType.FULL: full_component, ComponentType.SWA: swa_component}
    order = [ComponentType.FULL, ComponentType.SWA] if full_first else [ComponentType.SWA, ComponentType.FULL]
    pending = {ct: [full[:4], full[4:]] for ct in order}
    if grouped:
        allocator.free_group_begin()
    cache._drain_device_frees(pending)
    if grouped:
        allocator.free_group_end()
    assert not pending
    assert owner.full.available_size() == owner.swa.available_size() == 32
    assert not owner.full.live.any() and not owner.swa.live.any()
    assert not owner.full_to_swa[4:12].any()
    with pytest.raises(RuntimeError, match="unowned page"):
        allocator.free_page_aligned_segments([full])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("live_tokens", [0, 4, 8])
def test_owned_swa_eviction_counts_current_pages_without_device_readback(device, live_tokens):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from sglang.srt.mem_cache.unified_cache.components.base import BASE_COMPONENT_TYPE, ComponentType, EvictLayer
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

    allocator, owner, _ = _swa(device=device)
    full = allocator.alloc_aligned_swa_tail(8, live_tokens)
    component = object.__new__(SWAComponent)
    component.cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    component.tree_core = SimpleNamespace(
        component_evictable_size_={ComponentType.SWA: 8},
        host_lru_lists={ComponentType.SWA: Mock()},
    )
    node = SimpleNamespace(id=7, component_data={
        BASE_COMPONENT_TYPE: SimpleNamespace(value=full),
        ComponentType.SWA: SimpleNamespace(value=full, host_value=None),
    })
    frees = defaultdict(list)
    equal = torch.equal
    def host_equal(a, b):
        assert a.device.type == b.device.type == "cpu"
        return equal(a, b)
    from contextlib import nullcontext
    capture = torch.cuda.nvtx.range("cpu_owned_swa_eviction") if device == "cuda" else nullcontext()
    with patch.object(allocator, "translate_swa_indices_for_transfer", side_effect=AssertionError("device translation forbidden")), patch.object(torch, "equal", side_effect=host_equal), capture:
        freed, host_freed = component.evict_component(node, frees, defaultdict(list), EvictLayer.DEVICE)
    assert freed == live_tokens and host_freed == 0
    assert component.tree_core.component_evictable_size_[ComponentType.SWA] == 0
    if live_tokens:
        expected = owner.metadata.host(full)[-live_tokens:]
        torch.testing.assert_close(owner.metadata.host(frees[ComponentType.SWA][0]), expected)
        allocator.free_swa_page_aligned_segments(frees[ComponentType.SWA])
    assert owner.swa.available_size() == 32
    assert owner.full.available_size() == 24
    allocator.free_full(full)
    assert owner.full.available_size() == 32


def test_owned_swa_eviction_rejects_partially_mapped_page():
    from sglang.srt.mem_cache.unified_cache.components.base import BASE_COMPONENT_TYPE, ComponentType, EvictLayer
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

    allocator, owner, _ = _swa()
    full = allocator.alloc_aligned_swa_tail(4, 4)
    allocator.clear_full_to_swa_mapping(full[:1])
    component = object.__new__(SWAComponent)
    component.cache = SimpleNamespace(token_to_kv_pool_allocator=allocator)
    component.tree_core = SimpleNamespace(component_evictable_size_={ComponentType.SWA: 4})
    cd = SimpleNamespace(value=full, host_value=None)
    node = SimpleNamespace(id=1, component_data={BASE_COMPONENT_TYPE: SimpleNamespace(value=full), ComponentType.SWA: cd})
    frees = defaultdict(list)
    with pytest.raises(AssertionError, match="partially mapped"):
        component.evict_component(node, frees, defaultdict(list), EvictLayer.DEVICE)
    assert cd.value is full and not frees
    assert component.tree_core.component_evictable_size_[ComponentType.SWA] == 4
    assert owner.full.available_size() == owner.swa.available_size() == 28


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_sm120_owner_activation_uses_real_platform_interface():
    from sglang.srt.environ import envs
    from sglang.srt.platforms import current_platform

    if not current_platform.is_cuda() or current_platform.get_device_capability() != (12, 0):
        pytest.skip("SM120 CUDA device required")
    allocator, _, _ = _swa(owned=False, device="cuda")
    rows = ReqToTokenPool(4, 64, "cuda", enable_memory_saver=False)
    with envs.SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES.override(False):
        assert not allocator.enable_cpu_owned_pages(torch.cuda.current_stream(), rows)
    with envs.SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES.override(True):
        assert allocator.enable_cpu_owned_pages(torch.cuda.current_stream(), rows)
    assert rows._cpu_kv_slots is allocator._cpu_kv_slots
    slots = allocator.alloc_aligned_swa_tail(8, 8)
    assert allocator._cpu_kv_slots.host(slots).tolist() == list(range(4, 12))
    allocator.free_page_aligned_segments([slots[:4], slots[4:]])
    assert allocator.full_available_size() == allocator.swa_available_size() == 32


@pytest.mark.parametrize("cols", [None, slice(1, 3), "span", "gather"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_slot_metadata_survives_static_plan_translation_and_padding(cols):
    from sglang.srt.mem_cache.kv_index_translator import KVIndexTranslator
    from sglang.srt.mem_cache.kv_loc_plan import IdSpaceKind, KVLocPlan, TokenSpan

    with patch("sglang.srt.mem_cache.kv_index_translator.get_parallel", return_value=SimpleNamespace(attn_dcp_size=1)):
        allocator, _, _ = _swa(owned=False, device="cuda")
        rows = ReqToTokenPool(4, 64, "cuda", enable_memory_saver=False)
        reader = KVIndexTranslator(req_to_token=rows.req_to_token, token_to_kv_pool_allocator=allocator, token_to_kv_pool=allocator.get_kvcache(), page_size=4, device="cuda")
        owner = CpuOwnedSwaPages(allocator, rows, torch.cuda.current_stream())
        allocator.full_attn_allocator, allocator.swa_attn_allocator = owner.full, owner.swa
        allocator._cpu_owned_pages = owner
        full = allocator.alloc_aligned_swa_tail(8, 8)
        if cols == "span":
            cols = TokenSpan(1, 6)
        elif cols == "gather":
            cols = owner.metadata.upload(torch.tensor([0, -1, 7]), "cuda")
        plan = KVLocPlan(source=reader, req_pool_indices=torch.tensor([0, 1], device="cuda"), seq_lens=torch.tensor([4, 4], device="cuda"), seq_lens_cpu=torch.tensor([4, 4]), write_virtual=full)
        batch = SimpleNamespace()
        plan.bind(batch, reader, cols=cols)
        batch.out_cache_loc = owner.metadata.pad_with_sink(batch.out_cache_loc, 16)
        for kind in (IdSpaceKind.FULL, IdSpaceKind.SLIDING_WINDOW):
            ids = reader.write_ids(batch, kind)
            torch.testing.assert_close(owner.metadata.host(ids), ids.cpu())
            assert owner.metadata.host(ids)[8:].tolist() == [0] * 8
        assert owner.metadata.pad_with_sink(full, 8) is full
        with pytest.raises(RuntimeError, match="Missing CPU metadata"):
            owner.metadata.pad_with_sink(full.clone(), 16)


@pytest.mark.parametrize("case", ["valid", "disabled", "sm", "tbo", "cp", "encoder", "overlap", "none", "decode", "profile", "missing_method", "no_allocator", "no_owner", "row_mismatch", "tree_mismatch", "runner_mismatch", "track_valid", "track_hisparse", "track_unaligned", "track_unified"])
def test_cuda_owned_scheduler_gate_fails_closed(case, monkeypatch):
    root = Path(__file__).resolve().parents[4] / "python/sglang/srt"
    tree = ast.parse((root / "managers/scheduler.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_init_flexkv_cpu_restore_pages")
    from sglang.srt.platforms.cuda import CudaSRTPlatform

    platform = CudaSRTPlatform()
    monkeypatch.setattr(platform, "get_device_capability", lambda _: (9, 0) if case == "sm" else (12, 0))
    execution = SimpleNamespace(features=SimpleNamespace(enable_encoder_swa_bounded_replay=case != "encoder"), overlap=SimpleNamespace(enable_two_batch_overlap=case == "tbo"))
    parallel = SimpleNamespace(pp_size=1, tp_size=8, attn_cp_size=4 if case == "cp" else 8, moe_ep_size=8, attn_dp_size=1, cp_strategy="interleave")
    owner = SimpleNamespace(metadata=CpuSlotMetadata(), full=SimpleNamespace(track_forward_use=False))
    allocator = SimpleNamespace(_cpu_owned_pages=owner, _cpu_kv_slots=owner.metadata,
        page_size=64 if case == "track_unaligned" else 256,
        get_kvcache=lambda: SimpleNamespace(kv_pools={}, _unified_kv=case == "track_unified"))
    rows = SimpleNamespace(_cpu_kv_slots=owner.metadata)
    runner = SimpleNamespace(forward_stream=object(), token_to_kv_pool_allocator=allocator, req_to_token_pool=rows)
    cache_tree = SimpleNamespace(_cpu_kv_slots=owner.metadata)
    cache = SimpleNamespace(_cpu_owned_pages=owner, token_to_kv_pool_allocator=allocator, req_to_token_pool=rows, _inner_cache=SimpleNamespace(tree_core=cache_tree), enable_cpu_restore_pages=Mock(return_value=allocator))
    scheduler = SimpleNamespace(tree_cache=cache, tp_worker=SimpleNamespace(model_runner=runner), enable_overlap=case != "overlap", spec_algorithm=SimpleNamespace(is_dspark=lambda: case != "none", is_none=lambda: case == "none"))
    scheduler.enable_hisparse = case == "track_hisparse"
    if case == "missing_method": del cache.enable_cpu_restore_pages
    if case == "no_allocator": cache.enable_cpu_restore_pages.return_value = None
    if case == "no_owner": cache._cpu_owned_pages = None
    if case == "row_mismatch": runner.req_to_token_pool = SimpleNamespace(_cpu_kv_slots=CpuSlotMetadata())
    if case == "tree_mismatch": cache_tree._cpu_kv_slots = CpuSlotMetadata()
    if case == "runner_mismatch": runner.token_to_kv_pool_allocator = object()
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "wrong" if case == "profile" else "dsv41")
    monkeypatch.delenv("FLEXKV_L2_CPU_OWNED_PAGES", raising=False)
    monkeypatch.delenv("FLEXKV_L2_CPU_PAGE_ALLOC", raising=False)
    namespace = dict(os=os, logger=logging.getLogger(__name__), current_platform=platform, envs=SimpleNamespace(SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES=SimpleNamespace(get=lambda: case != "disabled"), SGLANG_DSV41_CUDA_TRACK_FULL_PAGE_USE=SimpleNamespace(get=lambda: case.startswith("track_"))), get_device=lambda: SimpleNamespace(gpu_id=0), get_exec=lambda: execution, get_parallel=lambda: parallel, get_disagg=lambda: SimpleNamespace(disaggregation_mode="decode" if case == "decode" else "prefill"))
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(root / "managers/scheduler.py"), "exec"), namespace)
    initialize = namespace[fn.name]
    if case in ("valid", "disabled", "track_valid"):
        initialize(scheduler)
        assert scheduler._flexkv_cpu_owned_pages is (None if case == "disabled" else owner)
        assert owner.full.track_forward_use == (case == "track_valid")
    else:
        with pytest.raises(RuntimeError, match="CUDA CPU-owned SWA pages"):
            initialize(scheduler)
        assert scheduler._flexkv_cpu_restore_allocator is None


@pytest.mark.parametrize("ready", [False, True])
def test_off_queue_defers_reuse_until_result_generation_without_forward_wait(ready):
    from collections import deque
    from sglang.srt.mem_cache.allocator.restore_page_queue import RestorePageQueue, _ReleasedPages

    allocator = PagedTokenToKVPoolAllocator(8, 4, torch.float16, "cpu", None, True)
    allocator.alloc(8)
    queue = RestorePageQueue.__new__(RestorePageQueue)
    queue.nonblocking = True
    queue.active = torch.tensor([1, 2], dtype=torch.int64)
    queue.submitted = 2
    queue.completed = 0
    page1 = torch.tensor([1], dtype=torch.int64)
    page2 = torch.tensor([2], dtype=torch.int64)
    copied = Mock(synchronize=Mock(), query=Mock(side_effect=AssertionError("rank query")))
    last_use = Mock(synchronize=Mock(side_effect=AssertionError("forward wait")), query=Mock(return_value=ready))
    queue.pending = deque([
        _ReleasedPages(page1, page1.clone(), copied, last_use, 1),
        _ReleasedPages(page2, page2.clone(), copied, last_use, 2),
    ])
    queue.pending_count = 2
    allocator._cpu_restore_pages = queue
    assert allocator.total_free_size() == 8
    assert allocator.available_size() == 0
    assert allocator.alloc_aligned_restore(4) is None
    assert allocator.alloc(4) is None
    copied.synchronize.assert_not_called()
    queue.complete_forward(1)
    assert allocator.available_size() == 4
    slots = allocator.alloc_aligned_restore(4)
    assert slots.tolist() == [4, 5, 6, 7]
    assert torch.equal(slots._l2_cpu_slot_receipt[2], slots)
    assert allocator.alloc_aligned_restore(4) is None
    queue.complete_forward(2)
    assert allocator.alloc_aligned_restore(4).tolist() == [8, 9, 10, 11]
    assert allocator.total_free_size() == 0
    last_use.synchronize.assert_not_called()
    copied.query.assert_not_called()


def test_off_queue_validates_submit_and_complete_generation():
    from sglang.srt.mem_cache.allocator.restore_page_queue import RestorePageQueue

    queue = RestorePageQueue.__new__(RestorePageQueue)
    queue.nonblocking = True
    queue.submitted = queue.completed = 0
    queue.record_forward(4)
    with pytest.raises(RuntimeError, match="must increase"):
        queue.record_forward(4)
    with pytest.raises(RuntimeError, match="Invalid completed"):
        queue.complete_forward(5)
    queue.complete_forward(4)
    queue.complete_forward(2)
    assert queue.submitted == queue.completed == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA lifecycle test")
def test_off_swa_queue_does_not_reuse_inflight_page_on_cuda():
    allocator = SWATokenToKVPoolAllocator(
        32, 8, 4, torch.bfloat16, "cuda",
        SWAKVPool(size=32, size_swa=8, page_size=4, dtype=torch.bfloat16,
                  head_num=1, head_dim=8, swa_attention_layer_ids=[0],
                  full_attention_layer_ids=[1], device="cuda"), True,
    )
    forward, schedule = torch.cuda.Stream(), torch.cuda.Stream()
    assert allocator.enable_cpu_restore_pages(forward, nonblocking=True)
    with torch.cuda.stream(schedule):
        slots = allocator.alloc_aligned_swa_tail(8, 8)
        peer = allocator.translate_loc_from_full_to_swa(slots)
        payload = allocator.get_kvcache().swa_kv_pool.get_key_buffer(0).reshape(-1, 8)[:, 0]
        payload.fill_(3)
    schedule.synchronize()
    index = peer[:1].clone()
    torch.cuda.synchronize()
    read_done, completed = torch.cuda.Event(), torch.cuda.Event()
    with torch.cuda.stream(forward):
        read_done.record()
        torch.cuda._sleep(100_000_000)
        observed = torch.index_select(payload, 0, index)
        completed.record()
    allocator.record_cpu_restore_forward(1)
    with torch.cuda.stream(schedule):
        schedule.wait_event(read_done)
        allocator.free_swa_segment(slots[:4], start_pos=0)
        assert allocator.alloc_aligned_swa_tail(4, 4) is None
        assert allocator.swa_available_size() == 0
        assert allocator._conserve_swa_available_size() == 4
    completed.synchronize()
    assert observed.item() == 3
    allocator.complete_cpu_restore_forward(1)
    with torch.cuda.stream(schedule):
        restored = allocator.alloc_aligned_swa_tail(4, 4)
        receipt = restored._l2_cpu_slot_receipt
        assert receipt[3][0].item() == index.item()
        payload.index_fill_(0, receipt[3].to("cuda"), 9)
    schedule.synchronize()
    assert observed.item() == 3
