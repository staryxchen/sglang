import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from test_unified_byte_budget_sizing import _swa_factory

from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

ROWS = 4


def _pool(chunk_size: int = ROWS) -> SWAKVPool:
    pool = object.__new__(SWAKVPool)
    pool.swa_kv_pool = SimpleNamespace(cpu_offloading_chunk_size=chunk_size)
    return pool


def _rows(t: int):
    return torch.arange(ROWS * 2).reshape(ROWS, 2) + t * 100


def _chunk(num_tensors: int):
    """swa_kv_cpu is layers -> chunks -> tensors; one layer, one chunk here."""
    return [[[_rows(t) for t in range(num_tensors)]]]


class TestSWACpuCopyFilter(unittest.TestCase):
    def test_keeps_every_tensor_a_chunk_carries(self):
        """A quantized sub-pool puts the block scales in the same chunk as K/V.
        Trimming rows must not drop them: the load side unpacks whatever the get
        side produced, and a short chunk resumes against the wrong exponents."""
        row_mask = torch.tensor([True, False, True, False])

        filtered = _pool()._filter_swa_cpu_copy(swa_kv_cpu=_chunk(4), row_mask=row_mask)

        self.assertEqual(len(filtered[0][0]), 4)
        for t, tensor in enumerate(filtered[0][0]):
            expected = _rows(t)[row_mask]
            self.assertTrue(torch.equal(tensor, expected))

    def test_unquantized_chunk_is_unchanged(self):
        row_mask = torch.tensor([False, True, True, False])

        filtered = _pool()._filter_swa_cpu_copy(swa_kv_cpu=_chunk(2), row_mask=row_mask)

        self.assertEqual(len(filtered[0][0]), 2)
        self.assertEqual(filtered[0][0][0].shape[0], 2)

    def test_all_rows_kept_returns_the_input(self):
        original = _chunk(4)

        self.assertIs(
            _pool()._filter_swa_cpu_copy(
                swa_kv_cpu=original, row_mask=torch.tensor([True] * ROWS)
            ),
            original,
        )


class TestUnifiedSWATransfers(CustomTestCase):
    def test_offload_uses_physical_swa_pages(self):
        from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
            DecodeKVCacheOffloadManager,
        )

        for tombstone_tokens in (0, 4, 12):
            with self.subTest(tombstone_tokens=tombstone_tokens):
                bundle = _swa_factory(page_size=4)
                allocator = bundle.token_to_kv_pool_allocator
                indices = allocator.alloc(12)
                allocator.free_swa(indices[:tombstone_tokens])
                raw = bundle.unified_memory_pool._raw
                raw.copy_(torch.arange(raw.numel()).remainder(251).to(torch.uint8))
                manager = object.__new__(DecodeKVCacheOffloadManager)
                manager.token_to_kv_pool_allocator = allocator
                manager.kv_cache = bundle.token_to_kv_pool
                full, transfers = manager._resolve_offload_transfers(indices)
                self.assertTrue(torch.equal(full, indices))
                if tombstone_tokens == len(indices):
                    self.assertEqual(transfers, [])
                    continue
                expected_pages = allocator.swa_v2p_page_table[
                    indices[tombstone_tokens::4] // 4
                ]
                pages = transfers[0].device_indices[::4] // 4
                buffer = manager.kv_cache.swa_kv_pool.get_page_envelope_buffer()
                self.assertTrue(
                    torch.equal(buffer[pages].clone(), buffer[expected_pages])
                )
                self.assertTrue(torch.equal(pages, expected_pages))

    def test_cpu_copy_round_trip_with_request_index_and_swa_tombstone(self):
        bundle = _swa_factory(page_size=4)
        allocator = bundle.token_to_kv_pool_allocator
        pool = bundle.token_to_kv_pool
        indices = allocator.alloc(12)
        allocator.free_swa(indices[:4])
        raw = bundle.unified_memory_pool._raw
        raw.copy_(torch.arange(raw.numel()).remainder(251).to(torch.uint8))
        full_pages = allocator.translate_kv_indices_for_transfer(indices)[::4] // 4
        swa_pages = allocator.translate_swa_indices_for_transfer(indices[4:])[::4] // 4
        full_buffer, swa_buffer = (
            raw[: side.num_pages * side.entry_bytes_per_page].view(
                side.num_pages, side.entry_bytes_per_page
            )
            for side in (allocator.full_attn_allocator, allocator.swa_attn_allocator)
        )
        expected_full = full_buffer[full_pages].clone()
        expected_swa = swa_buffer[swa_pages].clone()

        # The buffers are CPU tensors; no device synchronization is needed.
        with mock.patch(
            "sglang.srt.mem_cache.memory_pool.current_platform.synchronize"
        ):
            saved = pool.get_cpu_copy(indices, req_pool_index=0)
            raw.zero_()
            pool.load_cpu_copy(saved, indices, req_pool_index=0)

        self.assertTrue(torch.equal(full_buffer[full_pages], expected_full))
        self.assertTrue(torch.equal(swa_buffer[swa_pages], expected_swa))
        self.assertEqual(saved["swa_mask"].tolist(), [False] * 4 + [True] * 8)


class TestTreeCpuSlotProvenance(unittest.TestCase):
    def _exercise(self, device, metadata):
        from array import array
        from collections import defaultdict

        from sglang.srt.mem_cache.base_prefix_cache import InsertResult
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components.base import (
            CacheTransferPhase,
            ComponentType,
        )
        from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
        from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

        full, swa = ComponentType.FULL, ComponentType.SWA
        allocator = SimpleNamespace(device=device, page_size=2, _cpu_kv_slots=metadata)
        cache = SimpleNamespace(
            enable_session_radix_cache=False,
            token_to_kv_pool_allocator=allocator,
        )
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=2,
            tree_components=(full, swa),
        )
        full_component = FullComponent(cache, params)
        swa_component = object.__new__(SWAComponent)
        super(SWAComponent, swa_component).__init__(cache, params)
        core = UnifiedTreeCore(params, {full: full_component, swa: swa_component})
        self.assertIsNone(core._cpu_kv_slots)
        core._cpu_kv_slots = metadata
        cache.tree_core = core

        def slots(values, dtype=torch.int64):
            host = torch.tensor(values, dtype=dtype)
            return metadata.upload(host, device) if metadata is not None else host.to(device)

        def check(value, expected):
            actual = metadata.host(value) if metadata is not None else value.cpu()
            self.assertEqual(actual.tolist(), expected)

        original = slots([4, 5, 8, 9, 12, 13])
        key = RadixKey(array("q", range(6)))
        leaf = core._add_new_node(core.root_node, key, original)
        leaf.component_data[swa].value = slots([24, 25, 28, 29, 32, 33])
        core.component_evictable_size_[swa] = 6
        core.lru_lists[swa].insert_mru(leaf)
        parent, _ = core._split_node(key, leaf, 2)
        check(parent.component_data[full].value, [4, 5])
        check(leaf.component_data[full].value, [8, 9, 12, 13])
        check(parent.component_data[swa].value, [24, 25])
        check(leaf.component_data[swa].value, [28, 29, 32, 33])
        check(core.collect_full_device_indices(leaf.id, core.root_node.id), [4, 5, 8, 9, 12, 13])
        if metadata is not None:
            metadata.host(original).fill_(99)
            check(parent.component_data[full].value, [4, 5])
            check(leaf.component_data[full].value, [8, 9, 12, 13])

        leaf.component_data[full].value = None
        core._unevict_node_on_insert(leaf, slots([16, 17, 20, 21]))
        check(leaf.component_data[full].value, [16, 17, 20, 21])
        actions = []
        swa_component._recover_from_incoming(
            node=leaf,
            incoming_full=slots([28, 29, 32, 33]),
            start=2,
            end=6,
            result=InsertResult(prefix_len=0),
            cache_actions=actions,
        )
        check(leaf.component_data[full].value, [28, 29, 32, 33])

        allocator.translate_swa_indices_for_transfer = lambda indices: slots(
            [0, 0, 44, 45], dtype=torch.int32
        )
        check(swa_component._translate_full_to_swa(leaf.component_data[full].value), [0, 0, 44, 45])
        device_frees, host_frees = defaultdict(list), defaultdict(list)
        freed, _ = swa_component.evict_component(leaf, device_frees, host_frees)
        self.assertEqual(freed, 2)
        check(device_frees[swa][0], [32, 33])
        leaf.component_data[swa].value = slots([0, 0, 44, 45])
        allocator.page_size = 1
        core.component_evictable_size_[swa] += 4
        device_frees.clear()
        freed, _ = swa_component.evict_component(leaf, device_frees, host_frees)
        self.assertEqual(freed, 2)
        check(device_frees[swa][0], [32, 33])

        leaf.component_data[full].host_value = torch.arange(4)
        leaf.component_data[full].value = None
        full_component.commit_hicache_transfer(
            leaf,
            CacheTransferPhase.LOAD_BACK,
            [PoolTransfer(name=PoolName.KV, device_indices=slots([48, 49, 52, 53]), nodes_to_load=[leaf.id])],
            cache_actions=[],
        )
        check(leaf.component_data[full].value, [48, 49, 52, 53])

    def test_cpu_registry(self):
        from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata

        self._exercise(torch.device("cpu"), CpuSlotMetadata())

    def test_disabled_registry(self):
        self._exercise(torch.device("cpu"), None)

    def test_fake_registry_routes_clone_cat_upload(self):
        from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata

        metadata = mock.Mock(wraps=CpuSlotMetadata())
        self._exercise(torch.device("cpu"), metadata)
        self.assertGreaterEqual(metadata.clone.call_count, 9)
        metadata.cat.assert_called_once()
        self.assertGreater(metadata.upload.call_count, 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_registry_and_storage_alias_lifetime(self):
        from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata

        self._exercise(torch.device("cuda"), CpuSlotMetadata())


if __name__ == "__main__":
    unittest.main()
