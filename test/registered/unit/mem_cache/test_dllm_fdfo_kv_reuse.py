"""Tests dLLM FDFO KV slot reuse in alloc_for_extend."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.dllm.mixin.scheduler import DllmManager, SchedulerDllmMixin
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocation import (
    _last_loc_for_extend,
    _prefix_kv_indices,
    alloc_for_extend,
    write_cache_indices,
)
from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _FakeAllocator:
    def __init__(self, base=1000, page_size=1):
        self.base = base
        self.page_size = page_size
        self.alloc_calls = []
        self.extend_calls = []

    def available_size(self):
        return 1 << 30

    def alloc(self, need_size):
        self.alloc_calls.append(need_size)
        return torch.arange(self.base, self.base + need_size, dtype=torch.int64)

    def alloc_extend(
        self,
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        **kwargs,
    ):
        self.extend_calls.append(
            {
                "extend_num_tokens": extend_num_tokens,
                "seq_lens_cpu": seq_lens_cpu.tolist(),
            }
        )
        return torch.arange(self.base, self.base + extend_num_tokens, dtype=torch.int64)


class _FakeTreeCache:
    def __init__(self, allocator):
        self.page_size = allocator.page_size
        self.token_to_kv_pool_allocator = allocator

    def supports_prefix_sharing(self):
        return False

    def maybe_hand_to_session(self, req):
        pass

    def prefix_device_indices(self, req):
        return req.tree_prefix


def _make_req(rid, prefix, block_size, *, req_pool_idx=None, reuse=False):
    return SimpleNamespace(
        rid=rid,
        tree_prefix=torch.tensor(prefix, dtype=torch.int32),
        prefix_len=len(prefix),
        dllm_incomplete_ids=array("q", range(block_size)) if reuse else array("q"),
        inflight_middle_chunks=1 if req_pool_idx is not None else 0,
        kv=ReqKvInfo(
            req_pool_idx=req_pool_idx,
            kv_committed_len=len(prefix) if req_pool_idx is not None else 0,
            kv_allocated_len=(
                len(prefix) + block_size if req_pool_idx is not None else 0
            ),
        ),
    )


def _remove_allocated_req_slots(pool, *reqs):
    for req in reqs:
        if req.kv.req_pool_idx in pool.free_slots:
            pool.free_slots.remove(req.kv.req_pool_idx)


def _make_batch(pool, allocator, reqs, extend_lens):
    seq_lens_cpu = torch.tensor(
        [req.prefix_len + extend_len for req, extend_len in zip(reqs, extend_lens)],
        dtype=torch.int64,
    )
    return SimpleNamespace(
        device="cpu",
        reqs=reqs,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=_FakeTreeCache(allocator),
        hisparse_coordinator=None,
        prefix_lens=[req.prefix_len for req in reqs],
        extend_lens=extend_lens,
        seq_lens=seq_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
        extend_num_tokens=sum(extend_lens),
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: True,
    )


def _seed_retained_block(pool, req, values):
    prefix_len = req.prefix_len
    pool.req_to_token[req.kv.req_pool_idx, :prefix_len] = req.tree_prefix
    pool.req_to_token[req.kv.req_pool_idx, prefix_len : prefix_len + len(values)] = (
        torch.tensor(values, dtype=torch.int32)
    )


class TestDllmFdfoKvReuse(unittest.TestCase):
    def setUp(self):
        self.block_size = 4
        self.pool = ReqToTokenPool(
            size=8, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        override = get_context().override_server_args(
            attention_backend="torch_native", dcp_size=1
        )
        override.install()
        self.addCleanup(override.restore)

    def test_alloc_for_extend_mixed_reuse_allocates_only_fresh_and_writes_rows(self):
        allocator = _FakeAllocator(base=200)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        fresh = _make_req("fresh", [20, 21, 22, 23], self.block_size)
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused, fresh], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        self.assertEqual(allocator.alloc_calls, [4])
        # Allocation order is not semantically meaningful (ReqToTokenPool.alloc
        # picks whichever free slot is cheapest to pop), so only pin the
        # reused row's index and that the fresh row got a different, real slot.
        self.assertEqual(req_pool_indices_cpu[0].item(), 1)
        fresh_idx = req_pool_indices_cpu[1].item()
        self.assertNotEqual(fresh_idx, 1)
        self.assertEqual(out.tolist(), [100, 101, 102, 103, 200, 201, 202, 203])
        self.assertEqual(self.pool.req_to_token[1, 4:8].tolist(), [100, 101, 102, 103])
        self.assertEqual(
            self.pool.req_to_token[fresh_idx, 4:8].tolist(), [200, 201, 202, 203]
        )
        self.assertEqual(reused.kv.kv_allocated_len, 8)
        self.assertEqual(fresh.kv.kv_allocated_len, 8)

    def test_alloc_for_extend_all_reuse_allocates_nothing(self):
        allocator = _FakeAllocator(base=900)
        req0 = _make_req(
            "r0", [1, 2, 3, 4], self.block_size, req_pool_idx=1, reuse=True
        )
        req1 = _make_req(
            "r1", [5, 6, 7, 8], self.block_size, req_pool_idx=2, reuse=True
        )
        _remove_allocated_req_slots(self.pool, req0, req1)
        _seed_retained_block(self.pool, req0, [300, 301, 302, 303])
        _seed_retained_block(self.pool, req1, [400, 401, 402, 403])

        batch = _make_batch(self.pool, allocator, [req0, req1], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        self.assertEqual(allocator.alloc_calls, [])
        self.assertEqual(req_pool_indices_cpu.tolist(), [1, 2])
        self.assertEqual(out.tolist(), [300, 301, 302, 303, 400, 401, 402, 403])

    def test_alloc_for_extend_paged_mixed_reuse_skips_reused_rows(self):
        allocator = _FakeAllocator(base=500, page_size=4)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        fresh = _make_req("fresh", [20, 21, 22, 23], self.block_size)
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused, fresh], [4, 4])
        out, _, req_pool_indices_cpu = alloc_for_extend(batch)

        # See test_alloc_for_extend_mixed_reuse_allocates_only_fresh_and_writes_rows:
        # allocation order is not semantically meaningful.
        self.assertEqual(req_pool_indices_cpu[0].item(), 1)
        self.assertNotEqual(req_pool_indices_cpu[1].item(), 1)
        self.assertEqual(out.tolist(), [100, 101, 102, 103, 500, 501, 502, 503])
        self.assertEqual(
            allocator.extend_calls,
            [{"extend_num_tokens": 4, "seq_lens_cpu": [4, 8]}],
        )

    def test_alloc_for_extend_rejects_partial_retained_block_reuse(self):
        allocator = _FakeAllocator(base=700)
        reused = _make_req(
            "reuse", [10, 11, 12, 13], self.block_size, req_pool_idx=1, reuse=True
        )
        _remove_allocated_req_slots(self.pool, reused)
        _seed_retained_block(self.pool, reused, [100, 101, 102, 103])

        batch = _make_batch(self.pool, allocator, [reused], [2])
        with self.assertRaisesRegex(RuntimeError, "full block"):
            alloc_for_extend(batch)

    def test_dllm_manager_pop_aborted_reqs_removes_waiting_and_staging(self):
        manager = DllmManager(SimpleNamespace(max_running_requests=4))
        waiting = _make_req("abort-waiting", [1], self.block_size)
        staging = _make_req("abort-staging", [2], self.block_size)
        keep = _make_req("keep", [3], self.block_size)
        manager.waiting_queue = [waiting, keep]
        manager.staging_queue = [staging, waiting]

        aborted = manager.pop_aborted_reqs(False, "abort")

        self.assertEqual(
            [req.rid for req in aborted], ["abort-waiting", "abort-staging"]
        )
        self.assertEqual(manager.waiting_queue, [keep])
        self.assertEqual(manager.staging_queue, [])


class TestDllmFdfoResolvedBlockKeepsRow(unittest.TestCase):
    def test_resolved_block_keeps_row_until_next_block(self):
        """A resolved FDFO block used to hand its row back to the pool while the
        request kept running. An abort before the next block then skipped
        release_kv_cache (it only runs for row holders), leaking the request's
        tree lock and any KV the tree does not own."""
        pool = ReqToTokenPool(
            size=4, max_context_len=16, device="cpu", enable_memory_saver=False
        )
        req = SimpleNamespace(
            dllm_incomplete_ids=array("q"),
            is_dllm_prefill=lambda: False,
            kv=ReqKvInfo(kv_allocated_len=8, kv_committed_len=8),
        )
        pool.alloc([req])
        row = req.kv.req_pool_idx
        scheduler = SimpleNamespace(
            dllm_config=SimpleNamespace(
                first_done_first_out_mode=True,
                requires_separate_context_encoding=False,
            ),
            req_to_token_pool=pool,
            stash_chunked_request=Mock(),
        )

        SchedulerDllmMixin.finish_dllm_forward(scheduler, req)

        scheduler.stash_chunked_request.assert_called_once_with(req)
        self.assertTrue(req.kv.holds_kv)
        self.assertEqual(req.kv.req_pool_idx, row)
        self.assertNotIn(row, pool.free_slots)


class _DeviceSlotTensor(torch.Tensor):
    @staticmethod
    def wrap(value):
        return torch.Tensor._make_subclass(_DeviceSlotTensor, value, False)

    @property
    def device(self):
        return torch.device("cuda")


class TestAllocationCpuSlotMetadata(unittest.TestCase):
    def setUp(self):
        self.pool = ReqToTokenPool(
            size=2, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        self.metadata = CpuSlotMetadata()
        self.pool._cpu_kv_slots = self.metadata
        self.rows = torch.full_like(self.pool.req_to_token, -7)
        self.pool.req_to_token = _DeviceSlotTensor.wrap(self.pool.req_to_token)
        self.metadata.bind(self.pool.req_to_token, self.rows)

    def slots(self, host):
        host = torch.tensor(host, dtype=torch.int64)
        device = _DeviceSlotTensor.wrap(torch.full_like(host, 9999))
        self.metadata.bind(device, host)
        return device

    def test_write_updates_cpu_shadow_without_device_inference(self):
        values = self.slots([40, 41])
        self.pool.write((1, slice(0, 2)), values)
        self.assertEqual(self.rows[1, :2].tolist(), [40, 41])
        self.assertEqual(self.pool.req_to_token[1, :2].tolist(), [9999, 9999])

    def test_write_accepts_cpu_tensor_indices(self):
        values = self.metadata.clone(self.slots([4, 5]), dtype=torch.int32)
        self.pool.write((torch.tensor([1, 2]), torch.tensor([0, 1])), values)
        self.assertEqual(self.rows[[1, 2], [0, 1]].tolist(), [4, 5])

    def test_write_rejects_device_indices_before_mutating_shadow(self):
        with self.assertRaisesRegex(RuntimeError, "CPU request indices"):
            self.pool.write((self.slots([1]), slice(0, 1)), self.slots([4]))
        self.assertTrue(bool((self.rows == -7).all()))

    def test_write_requires_registered_device_values(self):
        with self.assertRaisesRegex(RuntimeError, "Missing CPU metadata"):
            self.pool.write((1, slice(0, 1)), _DeviceSlotTensor.wrap(torch.tensor([1])))
        self.assertTrue(bool((self.rows == -7).all()))

    def test_row_prefix_clone_survives_generation_reuse(self):
        row = self.pool.alloc_rows(1)[0]
        self.pool.write((row, slice(0, 2)), self.slots([20, 21]))
        req = _make_req("old", [20, 21], 1, req_pool_idx=row)
        prefix = _prefix_kv_indices(SimpleNamespace(req_to_token_pool=self.pool), req)
        generation = int(self.pool.req_generation[row])
        self.pool.free_rows([row])
        self.assertEqual(self.pool.alloc_rows(1), [row])
        self.pool.write((row, slice(0, 2)), self.slots([30, 31]))
        self.assertGreater(int(self.pool.req_generation[row]), generation)
        self.assertEqual(self.metadata.host(prefix).tolist(), [20, 21])
        self.assertEqual(prefix.dtype, torch.int64)
        self.pool.clear()
        self.assertGreater(int(self.pool.req_generation[row]), generation)

    def test_last_loc_cpu_prefix_is_uploaded_and_bound(self):
        prefix = self.slots([80, 81])
        batch = SimpleNamespace(
            req_to_token_pool=self.pool, prefix_lens=[2, 0, 4], device="cuda"
        )
        uploads = []

        def upload(host, device):
            uploads.append((host.clone(), device))
            value = _DeviceSlotTensor.wrap(host.clone())
            self.metadata.bind(value, host)
            return value

        with patch.object(self.metadata, "upload", side_effect=upload):
            last_loc = _last_loc_for_extend(
                batch, [prefix, torch.empty(0), self.slots([1, 2, 3, 4])], 4
            )
        self.assertEqual(last_loc.device.type, "cuda")
        self.assertEqual(self.metadata.host(last_loc).tolist(), [81, -1, -1])
        self.assertEqual(uploads[0][1], "cuda")

    def test_last_loc_unknown_nonempty_prefix_fails_loud(self):
        batch = SimpleNamespace(
            req_to_token_pool=self.pool, prefix_lens=[1], device="cpu"
        )
        with self.assertRaisesRegex(RuntimeError, "Missing CPU metadata"):
            _last_loc_for_extend(
                batch, [_DeviceSlotTensor.wrap(torch.tensor([9999]))], 4
            )

    def test_last_loc_zero_prefix_does_not_read_reused_row(self):
        self.rows[1].fill_(123)
        batch = SimpleNamespace(
            req_to_token_pool=self.pool, prefix_lens=[0], device="cpu"
        )
        last_loc = _last_loc_for_extend(batch, [torch.empty(0)], 4)
        self.assertEqual(last_loc.tolist(), [-1])

    def test_triton_writer_updates_shadow_without_pool_write(self):
        requests = torch.tensor([1, 2])
        prefixes = torch.tensor([2, 0])
        sequences = torch.tensor([4, 1])
        extends = sequences - prefixes
        kernel = MagicMock()
        with (
            patch(
                "sglang.srt.mem_cache.allocation.attention_backends",
                return_value=("triton", "triton"),
            ),
            patch("sglang.srt.mem_cache.allocation.support_triton", return_value=True),
            patch("sglang.srt.mem_cache.allocation.write_req_to_token_pool_triton", kernel),
            patch.object(
                self.pool, "write", side_effect=AssertionError("Triton bypasses write")
            ),
        ):
            write_cache_indices(
                self.slots([50, 51, 60]),
                requests,
                requests,
                prefixes,
                prefixes,
                sequences,
                sequences,
                extends,
                extends,
                [self.slots([40, 41]), torch.empty(0, dtype=torch.int64)],
                self.pool,
            )
        self.assertEqual(self.rows[1, :4].tolist(), [40, 41, 50, 51])
        self.assertEqual(self.rows[2, :1].tolist(), [60])
        kernel.__getitem__.assert_called_once_with((2,))

    def test_real_cpu_paged_extend_with_metadata(self):
        pool = ReqToTokenPool(
            size=2, max_context_len=8, device="cpu", enable_memory_saver=False
        )
        pool._cpu_kv_slots = CpuSlotMetadata()
        allocator = _FakeAllocator(base=200, page_size=4)
        req = _make_req("fresh", [100, 101], 2)
        batch = _make_batch(pool, allocator, [req], [2])
        batch.is_dllm = lambda: False
        with get_context().override_server_args(
            attention_backend="torch_native", dcp_size=1
        ):
            out, _, rows = alloc_for_extend(batch)
        self.assertEqual(out.tolist(), [200, 201])
        self.assertEqual(
            pool.req_to_token[int(rows[0]), :4].tolist(), [100, 101, 200, 201]
        )

    def test_dllm_mixed_reuse_clones_and_concats_device_metadata(self):
        allocator = _FakeAllocator(base=200, page_size=4)
        reused = _make_req("reused", [8, 9], 2, req_pool_idx=1, reuse=True)
        fresh = _make_req("fresh", [20, 21], 2)
        fresh.tree_prefix = self.slots([20, 21])
        _remove_allocated_req_slots(self.pool, reused)
        self.pool.write((1, slice(0, 4)), self.slots([8, 9, 10, 11]))
        batch = _make_batch(self.pool, allocator, [reused, fresh], [2, 2])
        last_locs = []

        def alloc_extend(*args, **kwargs):
            last_locs.append(self.metadata.host(args[4]).tolist())
            return self.slots([200, 201])

        def upload(host, device):
            value = _DeviceSlotTensor.wrap(host.clone())
            self.metadata.bind(value, host)
            return value

        with (
            patch.object(allocator, "alloc_extend", side_effect=alloc_extend),
            patch.object(self.metadata, "upload", side_effect=upload),
            get_context().override_server_args(
                attention_backend="torch_native", dcp_size=1
            ),
        ):
            out, _, rows = alloc_for_extend(batch)
        self.assertEqual(last_locs, [[9, 21]])
        self.assertEqual(self.metadata.host(out).tolist(), [10, 11, 200, 201])
        self.assertEqual(self.rows[int(rows[1]), :4].tolist(), [20, 21, 200, 201])
        self.pool.write((1, slice(2, 4)), self.slots([30, 31]))
        self.assertEqual(self.metadata.host(out).tolist(), [10, 11, 200, 201])


if __name__ == "__main__":
    unittest.main()
