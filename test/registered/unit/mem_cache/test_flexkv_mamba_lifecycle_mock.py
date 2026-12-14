"""Dependency-free lifecycle tests (not CUDA/SDK integration tests).

Compile the production classes unchanged, omitting only module imports and
unrelated module-level initialization. This lets the CPU ownership/ordering
contract run on development hosts without torch, Triton or the FlexKV extension.
Run directly with python3; the regular hybrid-cache suite tests real torch too.
"""

import ast
import contextlib
import dataclasses
import logging
import os
import sys
import threading
import time
import unittest
from collections import OrderedDict, namedtuple
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "python/sglang/srt/mem_cache/storage/flexkv"


class Tensor:
    def __init__(self, values, *, cuda=False):
        self.values = list(values)
        self.is_cuda = cuda
        self.device = "cuda" if cuda else "cpu"
        self.shape = (len(self.values),)

    def numel(self):
        return len(self.values)

    def __len__(self):
        return len(self.values)

    def __getitem__(self, item):
        value = self.values[item]
        return Tensor(value if isinstance(item, slice) else [value], cuda=self.is_cuda)

    def __setitem__(self, item, value):
        if isinstance(item, slice):
            self.values[item] = [value] * len(self.values[item])
        else:
            self.values[item] = value

    def reshape(self, *args):
        return self

    def item(self):
        assert len(self.values) == 1
        return self.values[0]

    def clone(self):
        return Tensor(self.values, cuda=self.is_cuda)

    def copy_(self, other, **kwargs):
        self.values = list(other.values)
        return self


class Base:
    pass


def load_production():
    ns = {
        "__name__": __name__,
        "dataclass": dataclasses.dataclass,
        "contextmanager": contextlib.contextmanager,
        "BasePrefixCache": Base,
        "logging": logging,
        "logger": logging.getLogger(__name__),
        "time": time,
        "OrderedDict": OrderedDict,
        "torch": SimpleNamespace(
            Tensor=Tensor,
            bool="bool",
            int64="int64",
            device=lambda value: SimpleNamespace(type=str(value)),
            zeros=lambda count, **kwargs: Tensor([False] * count),
        ),
        "_request_key": lambda handle: handle,
        "_namespace_kwargs": lambda *args: {},
        "ComponentType": SimpleNamespace(FULL="full", MAMBA="mamba", SWA="swa"),
        "EvictParams": lambda **kwargs: SimpleNamespace(**kwargs),
        "SKIP_STORE": False,
        "PROF": SimpleNamespace(count=lambda *a: None, gauge=lambda *a: None,
                                stage=lambda *a: contextlib.nullcontext()),
    }
    for filename, names in (
        (ROOT / "python/sglang/srt/arg_groups/model_override_base.py",
         {"ResolvingConfig", "resolving_view"}),
        ("__init__.py", {"_flexkv_factory"}),
        ("flexkv_cache_lifecycle.py", {"_RestoreLease", "FlexKVCacheLifecycleMixin"}),
        ("flexkv_hybrid_radix_cache.py", {
            "_LoadMarker", "_MambaRestore", "_StoreRequest", "_StoreAdmission",
            "_mamba_state_groups", "_null_stage", "FlexKVHybridRadixCache",
        }),
    ):
        tree = ast.parse((SOURCE / filename).read_text())
        selected = [node for node in tree.body if getattr(node, "name", None) in names]
        assert {node.name for node in selected} == names
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
            ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(SOURCE / filename), "exec"), ns)
    return ns


PRODUCTION = load_production()
CONFIG_MODULE = ModuleType("sglang.srt.arg_groups.overrides")
CONFIG_MODULE.resolving_view = PRODUCTION["resolving_view"]
Cache = PRODUCTION["FlexKVHybridRadixCache"]
Marker = PRODUCTION["_LoadMarker"]
Result = namedtuple("Result", [
    "device_prefix_len", "last_device_node", "last_host_node", "best_match_node",
    "host_hit_length", "cache_protected_len", "mamba_branching_seqlen",
    "full_kv_hit_length", "swa_branching_seqlen",
])


class Key:
    def __init__(self, length):
        self.length = length
        self.extra_key = None
        self.cache_salt = None

    def __len__(self):
        return self.length

    def page_aligned_view(self, page_size):
        return self


def make_cache(*, deferred=False, mamba=True, layerwise=False, batched=False):
    cache = Cache.__new__(Cache)
    cache._inner_cache = MagicMock()
    cache._inner_cache.supports_swa.return_value = False
    cache._inner_cache.is_eagle = False
    cache._inner_cache.is_root.return_value = False
    cache._inner_cache.ready_to_load_host_cache.return_value = -1
    cache._mamba = SimpleNamespace(mamba_checkpoint_grid=4) if mamba else None
    cache._mamba_restores = {}
    cache.token_to_kv_pool_allocator = MagicMock()
    cache.req_to_token_pool = SimpleNamespace(
        mamba_allocator=MagicMock(),
        translate_mamba_indices=lambda slot: Tensor([slot.item() + 100]),
    )
    cache.req_to_token_pool.mamba_allocator.alloc.return_value = Tensor([9])
    cache.flexkv_connector = MagicMock()
    cache.flexkv_connector._sync_ctx.needs_sync = False
    cache.flexkv_connector._sync_ctx.needs_sync_without_pp = False
    cache.flexkv_connector._uses_pp_stage_mapping.return_value = False
    cache.flexkv_connector.enable_layerwise = layerwise
    cache.flexkv_connector.start_load_kv_layerwise.return_value = (4, 0)
    cache.flexkv_connector.seal_layerwise_batch.return_value = 5
    cache._batch_restore_mappings = batched
    cache.flexkv_connector.defer_retrieve_wait = deferred
    cache.flexkv_connector.sync_load_ready.side_effect = lambda ready: ready
    cache.flexkv_connector.retrieve_kv.return_value = 4
    cache.flexkv_connector.retrieve_kv_launch.return_value = True
    cache.flexkv_connector.flush_pending_retrieves.return_value = 0
    cache.flexkv_connector.lookup_kv.return_value = (7, 4)
    cache.device = "cpu"
    cache.page_size = 4
    cache.disable = False
    cache._load_markers = {"req:0": Marker(4, 8)}
    cache._init_restore_state()
    cache._alloc_restore_slots = MagicMock(return_value=Tensor([20, 21, 22, 23]))
    cache._match_token_snapshot = lambda req, key: list(range(len(key)))
    cache._pending_layerwise_restore_rids = []
    cache._inflight_store_nodes = {}
    cache._pending_store_launches = {}
    cache._pending_store_copies = {}
    cache._pending_store_admission = None
    cache._inflight_store_requests = {}
    cache._store_submission_failed = False
    cache._store_generation = 0
    cache._node_lock = threading.Lock()
    cache.store_stream = None
    cache.flexkv_prefetch_window = None
    cache.cpu_prefix_probe = None
    req = SimpleNamespace(
        rid="req", cache_request_handle="req:0", last_node="node", prefix_len=4,
        kv=SimpleNamespace(cache_protected_len=4, mamba_pool_idx=Tensor([3]),
                           req_pool_idx=None, mamba_cow_src_index=Tensor([2]),
                           mamba_needs_clear=True),
        pending_restore_generation=None, pending_restore_slots=None,
        mamba_branching_seqlen=None, extra_key=None, cache_salt=None,
    )
    params = SimpleNamespace(req=req, host_hit_length=4)
    return cache, req, params


class TestMambaLifecycle(unittest.TestCase):
    def test_direct_restore_adopts_physical_destination_without_cow(self):
        cache, req, params = make_cache()
        loaded, _ = cache.init_load_back(params)
        self.assertEqual(loaded, 4)
        self.assertEqual(cache.flexkv_connector.retrieve_kv.call_args.kwargs, {"state_slot": 109})
        self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(req.kv.mamba_needs_clear)
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 3)
        self.assertFalse(cache._mamba_restores)
        self.assertEqual(req.pending_restore_slots.numel(), 4)

    def test_deferred_restore_keeps_old_binding_until_batch_fence(self):
        cache, req, params = make_cache(deferred=True)
        old_cow = req.kv.mamba_cow_src_index
        cache.init_load_back(params)
        self.assertEqual(cache.flexkv_connector.retrieve_kv_launch.call_args.kwargs, {"state_slot": 109})
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        self.assertIs(req.kv.mamba_cow_src_index, old_cow)
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "before checkpoint"):
            cache._require_mamba_restore_complete(req)
        self.assertEqual(cache.ready_to_load_host_cache(), -1)
        self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
        self.assertIsNone(req.kv.mamba_cow_src_index)
        self.assertFalse(cache._mamba_restores)

    def test_layerwise_constructor_registers_mamba_without_pp_collective(self):
        """Registered Mamba states must be accepted without cross-stage initialization waits."""
        component = SimpleNamespace(mamba_checkpoint_grid=4)
        pool = SimpleNamespace(request_window=None, swa_kv_pool=None,
                               mamba_pool=object(), full_attention_layer_id_mapping={2: 0})
        allocator = MagicMock()
        allocator.get_kvcache.return_value = pool
        inner = SimpleNamespace(components={"mamba": component}, req_to_token_pool=object(),
                                token_to_kv_pool_allocator=allocator, device="cpu",
                                page_size=4, disable=False)
        connector = MagicMock()
        connector.has_mamba = True
        connector.enable_layerwise = True
        connector.validates_batched_restore_destinations = True
        connector._batch_mapping_snapshots = True
        connector.cache_config.tokens_per_block = 4
        sync = connector._sync_ctx
        sync.needs_sync = True
        sync.needs_sync_without_pp = False
        sync.should_send_slot_mapping_to_remote = False
        sync.all_reduce_min.side_effect = AssertionError("cross-PP initialization wait")
        with patch.dict(PRODUCTION, {
            "FlexKVConnector": lambda **kwargs: connector,
            "FlexKVHostReleaseShim": lambda connector: object(),
            "DeepSeekV4HiSparseTokenToKVPoolAllocator": Base,
            "_mamba_state_groups": lambda pool: [],
            "os": os, "threading": threading,
            "envs": SimpleNamespace(SGLANG_FLEXKV_SWA_BRANCH_SNAPSHOT=SimpleNamespace(get=lambda: False)),
        }), patch.object(Cache, "_init_mamba_state", return_value=component), \
                patch.object(Cache, "_final_only_prefill_publish_enabled", return_value=False), \
                patch.object(Cache, "_flexkv_stores_swa", False), \
                patch.object(Cache, "_init_store_state"), \
                patch.object(Cache, "_install_store_move_gate"), \
                patch.object(Cache, "_configure_prefetch_window"), \
                patch.dict(os.environ, {"FLEXKV_BATCH_LAYERWISE_RESTORE": "1"}):
            cache = Cache(params=SimpleNamespace(is_eagle=False), inner_cache=inner,
                          model_config=None, server_args=SimpleNamespace(),
                          tp_rank=0, dp_rank=None, pp_rank=1, attn_cp_rank=0)
            self.assertIs(cache._mamba, component)
            self.assertTrue(cache._batch_restore_mappings)
            connector.register_layer_transfer_counter.assert_called_once_with(pool)
            connector.has_mamba = False
            with self.assertRaisesRegex(NotImplementedError, "registered state transfer"):
                Cache(params=SimpleNamespace(is_eagle=False), inner_cache=inner,
                      model_config=None, server_args=SimpleNamespace(),
                      tp_rank=0, dp_rank=None, pp_rank=1, attn_cp_rank=0)

    def test_layerwise_seal_adopts_without_releasing_dma_lease(self):
        """Forward must read the physical restore destination, without stale COW/clear."""
        for deferred in (False, True):
            for batched in (False, True):
                with self.subTest(deferred=deferred, batched=batched):
                    cache, req, params = make_cache(
                        layerwise=True, deferred=deferred, batched=batched)
                    req.kv.req_pool_idx = 2
                    cache.req_to_token_pool.req_index_to_mamba_index_mapping = {}
                    cache.init_load_back(params)
                    expected = {"state_slot": 109}
                    if batched:
                        expected["defer_launch"] = True
                    self.assertEqual(
                        cache.flexkv_connector.start_load_kv_layerwise.call_args.kwargs,
                        expected,
                    )
                    self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
                    cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
                    self.assertEqual(cache.ready_to_load_host_cache(), 5)
                    self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
                    self.assertEqual(
                        cache.req_to_token_pool.req_index_to_mamba_index_mapping[2].item(), 9)
                    self.assertIsNone(req.kv.mamba_cow_src_index)
                    self.assertFalse(req.kv.mamba_needs_clear)
                    self.assertEqual(len(cache._mamba_restores), 1)
                    cache.flexkv_connector.wait_layerwise_load.assert_not_called()
                    cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
                    # A later seal must not replay adoption over new request state.
                    req.kv.mamba_needs_clear = True
                    cache.ready_to_load_host_cache()
                    self.assertTrue(req.kv.mamba_needs_clear)
                    cache.req_to_token_pool.mamba_allocator.free.assert_not_called()

    def test_layerwise_release_requires_complete_dma_not_seal_or_poll(self):
        """A submitted transfer's destination cannot be recycled after a nonblocking poll."""
        cache, req, params = make_cache(layerwise=True)
        cache.init_load_back(params)
        cache.ready_to_load_host_cache()
        cache.flexkv_connector.drain_launched_loads()
        cache.flexkv_connector.wait_layerwise_load.side_effect = RuntimeError("not drained")
        with self.assertRaisesRegex(RuntimeError, "not drained"):
            cache.free_kv_row(req.kv, [(4, 8)])
        cache._inner_cache.free_kv_row.assert_not_called()
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        self.assertEqual(len(cache._mamba_restores), 1)
        self.assertEqual(len(cache._restore_leases), 1)
        cache.flexkv_connector.wait_layerwise_load.side_effect = None
        cache.flexkv_connector.wait_layerwise_load.reset_mock()
        cache.free_kv_row(req.kv, [(4, 8)])
        cache.free_kv_row(req.kv, [(8, 12)])
        cache.on_release(req, checkpointed=False)
        cache.flexkv_connector.wait_layerwise_load.assert_called_once_with("req:0")
        self.assertFalse(cache._mamba_restores)
        self.assertFalse(cache._restore_leases)
        self.assertEqual(cache.flexkv_connector.wait_layerwise_load.call_args.args, ("req:0",))
        self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
        cache.req_to_token_pool.mamba_allocator.free.assert_called_once()

    def test_layerwise_cancel_before_seal_retains_deferred_launch_until_drain(self):
        """Cancelled private slots remain live until even deferred DMA is fenced."""
        cache, req, params = make_cache(layerwise=True, batched=True)
        cache.init_load_back(params)
        cache.release_aborted_request(req.cache_request_handle)
        self.assertEqual(cache._pending_layerwise_restore_rids, ["req:0"])
        cache.ready_to_load_host_cache()
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        self.assertTrue(req.kv.mamba_needs_clear)
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        cache.flexkv_connector.flush_layerwise_loads.assert_called_once_with(["req:0"])
        cache.free_kv_row(req.kv, [(4, 8)])
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 9)
        self.assertFalse(cache._mamba_restores)
        cache.on_release(req, checkpointed=False)
        self.assertFalse(cache._aborted_restore_leases)

    def test_layerwise_release_agrees_on_failed_readiness_before_wait(self):
        """A rank-local failed flag cannot skip readiness and strand peers in wait."""
        for failed in (False, True):
            with self.subTest(failed=failed):
                cache, req, params = make_cache(layerwise=True)
                cache.init_load_back(params)
                cache.ready_to_load_host_cache()
                restore = next(iter(cache._mamba_restores.values()))
                restore.failed = failed
                cache.flexkv_connector.sync_load_ready.reset_mock()
                cache.flexkv_connector.sync_load_ready.side_effect = lambda ready: False
                with self.assertRaisesRegex(RuntimeError, "before checkpoint"):
                    cache.free_kv_row(req.kv, [(4, 8)])
                cache.flexkv_connector.sync_load_ready.assert_called_once_with(not failed)
                cache.flexkv_connector.wait_layerwise_load.assert_not_called()
                cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
                self.assertEqual(len(cache._mamba_restores), 1)

    def test_layerwise_partial_launch_keeps_slots_and_cannot_be_sealed(self):
        """A nonzero short/excess ACK cannot be treated as a drained or usable state."""
        for loaded in (2, 5):
            with self.subTest(loaded=loaded):
                cache, req, params = make_cache(layerwise=True)
                cache.flexkv_connector.start_load_kv_layerwise.return_value = (loaded, 0)
                with self.assertRaisesRegex(RuntimeError, "Unexpected layerwise restore length"):
                    cache.init_load_back(params)
                with self.assertRaisesRegex(RuntimeError, "reset is required"):
                    cache.ready_to_load_host_cache()
                cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
                cache.token_to_kv_pool_allocator.free.assert_not_called()
                self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
                cache.reset()
                self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 9)

    def test_layerwise_reset_does_not_free_adopted_request_state(self):
        """Reset fences DMA but cannot free a slot whose ownership moved to the request."""
        cache, req, params = make_cache(layerwise=True)
        cache.init_load_back(params)
        cache.ready_to_load_host_cache()
        cache.release_aborted_request(req.cache_request_handle)
        cache.reset()
        self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_count, 1)
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 3)
        self.assertFalse(cache._mamba_restores)

    def test_layerwise_seal_failure_cannot_adopt_on_retry(self):
        """An uncertain seal keeps both destination ledgers until reset, not a second seal."""
        cache, req, params = make_cache(layerwise=True, batched=True)
        cache.init_load_back(params)
        cache.flexkv_connector.seal_layerwise_batch.side_effect = RuntimeError("unknown ACK")
        with self.assertRaisesRegex(RuntimeError, "unknown ACK"):
            cache.ready_to_load_host_cache()
        cache.flexkv_connector.seal_layerwise_batch.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "reset is required"):
            cache.ready_to_load_host_cache()
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        self.assertTrue(req.kv.mamba_needs_clear)
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        self.assertEqual(len(cache._mamba_restores), 1)

    def test_layerwise_pp_readiness_never_waits_for_other_stages(self):
        """PP stages may have different state slots and enter seal at different times."""
        for tp in (False, True):
            with self.subTest(tp=tp):
                cache, req, params = make_cache(layerwise=True, batched=True)
                sync = cache.flexkv_connector._sync_ctx
                sync.needs_sync = True
                sync.needs_sync_without_pp = tp

                def reduce(value, *, skip_pp=False):
                    self.assertTrue(skip_pp, "cross-PP wait would deadlock stage-local GET")
                    return value

                sync.all_reduce_min.side_effect = reduce
                sync.all_reduce_minmax_values.return_value = ([109], [109])
                cache.init_load_back(params)
                cache.ready_to_load_host_cache()
                self.assertEqual(req.kv.mamba_pool_idx.item(), 9)
                self.assertEqual(sync.all_reduce_min.call_count, int(tp))
                if tp:
                    sync.all_reduce_minmax_values.assert_called_once_with([109], skip_pp=True)
                else:
                    sync.all_reduce_minmax_values.assert_not_called()

    def test_known_failure_preserves_old_state_and_branch(self):
        cache, req, params = make_cache()
        old = req.kv.mamba_cow_src_index
        cache.flexkv_connector.retrieve_kv.return_value = 0
        self.assertEqual(cache.init_load_back(params)[0], 0)
        self.assertEqual(req.mamba_branching_seqlen, 8)
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        self.assertIs(req.kv.mamba_cow_src_index, old)
        self.assertTrue(req.kv.mamba_needs_clear)
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 9)
        self.assertFalse(cache._restore_leases)
        self.assertFalse(cache._mamba_restores)

    def test_full_allocation_exception_still_joins_readiness(self):
        cache, req, params = make_cache()
        cache._alloc_restore_slots.side_effect = RuntimeError("allocation failed")
        self.assertEqual(cache.init_load_back(params)[0], 0)
        cache.flexkv_connector.sync_load_ready.assert_called_once_with(False)
        cache.flexkv_connector.retrieve_kv.assert_not_called()
        self.assertEqual(req.mamba_branching_seqlen, 8)

    def test_shared_host_checkpoint_restores_into_distinct_private_slots(self):
        cache, first, first_params = make_cache(deferred=True)
        _, second, second_params = make_cache(deferred=True)
        second.cache_request_handle = "second:0"
        second.kv.mamba_pool_idx = Tensor([4])
        cache._load_markers[second.cache_request_handle] = Marker(4, 8)
        cache.req_to_token_pool.mamba_allocator.alloc.side_effect = [Tensor([9]), Tensor([10])]
        cache.init_load_back(first_params)
        cache.init_load_back(second_params)
        self.assertEqual(len(cache._mamba_restores), 2)
        cache.seal_deferred_restores()
        self.assertEqual(first.kv.mamba_pool_idx.item(), 9)
        self.assertEqual(second.kv.mamba_pool_idx.item(), 10)
        self.assertFalse(cache._mamba_restores)
        mapped = [call.kwargs["state_slot"] for call in cache.flexkv_connector.retrieve_kv_launch.call_args_list]
        self.assertEqual(mapped, [109, 110])

    def test_state_allocation_failure_prevents_dma(self):
        cache, req, params = make_cache()
        cache.req_to_token_pool.mamba_allocator.alloc.return_value = None
        self.assertEqual(cache.init_load_back(params)[0], 0)
        cache.flexkv_connector.retrieve_kv.assert_not_called()
        cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(req.mamba_branching_seqlen, 8)

    def test_rank_slot_disagreement_prevents_dma(self):
        cache, req, params = make_cache()
        cache.flexkv_connector._sync_ctx.needs_sync = True
        cache.flexkv_connector._sync_ctx.needs_sync_without_pp = True
        cache.flexkv_connector._sync_ctx.all_reduce_minmax_values.return_value = ([109], [110])
        self.assertEqual(cache.init_load_back(params)[0], 0)
        cache.flexkv_connector.retrieve_kv.assert_not_called()
        cache.req_to_token_pool.mamba_allocator.free.assert_called_once()

    def test_translation_error_participates_in_rank_readiness(self):
        cache, req, params = make_cache()
        cache.req_to_token_pool.translate_mamba_indices = MagicMock(side_effect=ValueError("mapping"))
        self.assertEqual(cache.init_load_back(params)[0], 0)
        cache.flexkv_connector.sync_load_ready.assert_called_once_with(False)
        cache.req_to_token_pool.mamba_allocator.free.assert_called_once()
        cache.flexkv_connector.retrieve_kv.assert_not_called()

    def test_launch_exception_holds_destination_until_reset(self):
        cache, req, params = make_cache()
        cache.flexkv_connector.retrieve_kv.side_effect = RuntimeError("unknown ack")
        with self.assertRaisesRegex(RuntimeError, "unknown ack"):
            cache.init_load_back(params)
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        self.assertEqual(req.mamba_branching_seqlen, 8)
        with self.assertRaisesRegex(RuntimeError, "reset is required"):
            cache.seal_deferred_restores()
        self.assertEqual(len(cache._mamba_restores), 1)
        order = []
        cache.flexkv_connector.reset.side_effect = lambda: order.append("fence")
        cache.req_to_token_pool.mamba_allocator.free.side_effect = lambda slot: order.append("free-state")
        cache.reset()
        self.assertLess(order.index("fence"), order.index("free-state"))
        self.assertFalse(cache._mamba_restores)
        cache.token_to_kv_pool_allocator.free.assert_called_once()

    def test_deferred_failure_is_sticky_and_never_adopted_on_second_seal(self):
        cache, req, params = make_cache(deferred=True)
        cache.init_load_back(params)
        cache.flexkv_connector.flush_pending_retrieves.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "did not complete"):
            cache.seal_deferred_restores()
        cache.flexkv_connector.flush_pending_retrieves.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "reset is required"):
            cache.seal_deferred_restores()
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        self.assertEqual(req.mamba_branching_seqlen, 8)
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()

    def test_abort_cannot_free_dma_destination_or_adopt_it(self):
        cache, req, params = make_cache(deferred=True)
        cache.init_load_back(params)
        cache.release_aborted_request(req.cache_request_handle)
        cache.flexkv_connector.release_pending.assert_not_called()
        cache.flexkv_connector.cancel_prefetch.assert_not_called()
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        self.assertFalse(cache._restore_leases)
        self.assertEqual(len(cache._aborted_restore_leases), 1)
        cache.seal_deferred_restores()
        self.assertEqual(cache.req_to_token_pool.mamba_allocator.free.call_args.args[0].item(), 9)
        self.assertEqual(req.kv.mamba_pool_idx.item(), 3)
        cache.reset()
        cache.req_to_token_pool.mamba_allocator.free.assert_called_once()

    def test_abort_row_cleanup_is_blocked_until_dma_fence(self):
        cache, req, params = make_cache(deferred=True)
        cache.init_load_back(params)
        cache.release_aborted_request(req.cache_request_handle)
        with self.assertRaisesRegex(RuntimeError, "row release"):
            cache.free_kv_row(req.kv, [(4, 8)])
        with self.assertRaisesRegex(RuntimeError, "row release"):
            cache.on_release(req, checkpointed=False)
        cache._inner_cache.free_kv_row.assert_not_called()
        self.assertEqual(len(cache._aborted_restore_leases), 1)
        cache.seal_deferred_restores()
        cache.free_kv_row(req.kv, [(4, 8)])
        cache.on_release(req, checkpointed=False)
        cache._inner_cache.free_kv_row.assert_called_once()
        self.assertFalse(cache._aborted_restore_leases)

    def test_failed_reset_fence_does_not_free_state(self):
        cache, req, params = make_cache(deferred=True)
        cache.init_load_back(params)
        cache.flexkv_connector.reset.side_effect = RuntimeError("DMA not drained")
        with self.assertRaisesRegex(RuntimeError, "DMA not drained"):
            cache.reset()
        cache.req_to_token_pool.mamba_allocator.free.assert_not_called()
        self.assertEqual(len(cache._mamba_restores), 1)

    def test_full_only_restore_has_no_state_mapping(self):
        cache, req, params = make_cache(mamba=False)
        self.assertEqual(cache.init_load_back(params)[0], 4)
        self.assertEqual(cache.flexkv_connector.retrieve_kv.call_args.kwargs, {})
        cache.req_to_token_pool.mamba_allocator.alloc.assert_not_called()

    def test_host_hit_recomputes_branch_and_remembers_fallback(self):
        cache, req, _ = make_cache()
        cache._inner_cache.match_prefix.return_value = Result(4, "node", "node", "node", 0, 4, 8, 8, None)
        result = cache.match_prefix(SimpleNamespace(req=req, key=Key(12)))
        self.assertEqual(result.host_hit_length, 4)
        self.assertIsNone(result.mamba_branching_seqlen)
        self.assertEqual(cache._load_markers[req.cache_request_handle].mamba_branching_seqlen, 8)

    def test_store_uses_deduplicated_frozen_physical_slot_and_holds_lock(self):
        cache, req, _ = make_cache()
        cache._inner_cache.path_device_indices.return_value = Tensor(range(4))
        cache._inner_cache.tree_core.get_component_device_value.return_value = Tensor([70])
        match = SimpleNamespace(last_device_node="frozen", device_prefix_len=4)
        cache._store_prefix(req, prepared_key=Key(4), prepared_match=match)
        pending = next(iter(cache._pending_store_copies.values()))
        self.assertEqual(pending.state_slot, 170)
        cache._inner_cache.dec_lock_ref.assert_not_called()
        cache._validate_store_mapping = MagicMock()
        cache.flexkv_connector.sync_ready_store_rids.side_effect = lambda rids, **kwargs: rids
        cache._launch_pending_stores()
        store = cache.flexkv_connector.submit_store_kv_batch.call_args.args[0][0]
        self.assertEqual(store["state_slot"], 170)
        cache._inner_cache.dec_lock_ref.assert_not_called()
        cache.flexkv_connector.poll_store_kv_batch.return_value = [12]
        cache._launch_pending_stores()
        cache._inner_cache.dec_lock_ref.assert_not_called()
        cache.flexkv_connector.check_completed_stores.return_value = [pending.store_key]
        cache._drain_completed_stores()
        cache._inner_cache.dec_lock_ref.assert_called_once()

    def test_missing_frozen_state_never_stores_active_slot(self):
        cache, req, _ = make_cache()
        cache._inner_cache.path_device_indices.return_value = Tensor(range(4))
        cache._inner_cache.tree_core.get_component_device_value.return_value = None
        cache._store_prefix(req, prepared_key=Key(4), prepared_match=SimpleNamespace(
            last_device_node="frozen", device_prefix_len=4))
        self.assertFalse(cache._pending_store_copies)
        cache._inner_cache.inc_lock_ref.assert_not_called()

    def test_full_only_store_does_not_schedule_mamba_write(self):
        cache, req, _ = make_cache(mamba=False)
        cache._inner_cache.path_device_indices.return_value = Tensor(range(4))
        cache._store_prefix(req, prepared_key=Key(4), prepared_match=SimpleNamespace(
            last_device_node="frozen", device_prefix_len=4))
        cache._validate_store_mapping = MagicMock()
        cache.flexkv_connector.sync_ready_store_rids.side_effect = lambda rids, **kwargs: rids
        cache._launch_pending_stores()
        self.assertNotIn("state_slot", cache.flexkv_connector.submit_store_kv_batch.call_args.args[0][0])

    def test_state_groups_preserve_original_views_and_dtypes(self):
        temporal = SimpleNamespace(dtype="float32", untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 1))
        conv = SimpleNamespace(dtype="bfloat16", untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: 2))
        pool = SimpleNamespace(_iter_transfer_state_entries=lambda: iter([
            ("temporal", temporal, 0, 3), ("conv", conv, 1, 3)]))
        groups = PRODUCTION["_mamba_state_groups"](pool)
        self.assertIs(groups[0]["buffers"][0], temporal)
        self.assertIs(groups[1]["buffers"][0], conv)
        self.assertEqual(groups[0]["layer_ids"], [3])

    def test_existing_request_row_mapping_is_updated_on_adoption(self):
        cache, req, params = make_cache()
        req.kv.req_pool_idx = 2
        cache.req_to_token_pool.req_index_to_mamba_index_mapping = {}
        cache.init_load_back(params)
        self.assertEqual(cache.req_to_token_pool.req_index_to_mamba_index_mapping[2].item(), 9)

    def test_mamba_source_waits_for_producer_and_retains_lock_through_staging(self):
        cache, req, _ = make_cache()
        cache.device = "cuda"
        cache.store_stream = MagicMock()
        cache._inner_cache.path_device_indices.return_value = Tensor(range(4))
        cache._inner_cache.tree_core.get_component_device_value.return_value = Tensor([70])
        producer, ready = MagicMock(), MagicMock()
        ready.query.return_value = False
        cuda = SimpleNamespace(Event=MagicMock(side_effect=[producer, ready]),
                               current_stream=lambda: "forward",
                               stream=lambda stream: contextlib.nullcontext())
        torch = SimpleNamespace(device=lambda value: SimpleNamespace(type=str(value)),
                                int64="int64", cuda=cuda,
                                empty=lambda shape, **kwargs: Tensor([0] * shape[0]))
        with patch.dict(PRODUCTION, {"torch": torch}):
            cache._store_prefix(req, prepared_key=Key(4), prepared_match=SimpleNamespace(
                last_device_node="frozen", device_prefix_len=4))
        producer.record.assert_called_once_with("forward")
        cache.store_stream.wait_event.assert_called_once_with(producer)
        ready.record.assert_called_once_with(cache.store_stream)
        cache.flexkv_connector.sync_ready_store_rids.side_effect = lambda rids, **kwargs: rids
        cache._launch_pending_stores()
        cache.flexkv_connector.submit_store_kv_batch.assert_not_called()
        cache._inner_cache.dec_lock_ref.assert_not_called()
        ready.query.return_value = True
        cache._validate_store_mapping = MagicMock()
        cache._launch_pending_stores()
        cache.flexkv_connector.submit_store_kv_batch.assert_called_once()
        cache._inner_cache.dec_lock_ref.assert_not_called()

    def test_unsupported_mamba_modes_fail_before_registration(self):
        class Component:
            int8_ckpt_pool = None
            _mamba_pool_host = None

        module_name = "sglang.srt.mem_cache.unified_cache.components.mamba"
        module = ModuleType(module_name)
        module.MambaComponent = Component
        for mode in ("extra_buffer", "int8", "host", "replay", "sibling", "swa", "pd", "spec", "pp", "cp"):
            with self.subTest(mode=mode), patch.dict(sys.modules, {
                module_name: module, CONFIG_MODULE.__name__: CONFIG_MODULE,
            }):
                component = Component()
                inner = SimpleNamespace(components={"full": object(), "mamba": component},
                                        disable=False, enable_mamba_extra_buffer=True)
                pool = SimpleNamespace(replayssm_write_pos=None, _slot_siblings=[])
                kv = SimpleNamespace(mamba_pool=pool, full_attention_layer_id_mapping={1: 0})
                args = SimpleNamespace()
                if mode == "extra_buffer":
                    inner.enable_mamba_extra_buffer = False
                elif mode == "int8":
                    component.int8_ckpt_pool = object()
                elif mode == "host":
                    component._mamba_pool_host = object()
                elif mode == "replay":
                    pool.replayssm_write_pos = object()
                elif mode == "sibling":
                    pool._slot_siblings = [object()]
                elif mode == "swa":
                    inner.components["swa"] = object()
                elif mode == "pd":
                    args.disaggregation_mode = "decode"
                elif mode == "spec":
                    args.speculative_algorithm = "EAGLE"
                elif mode == "pp":
                    args.pp_size = 2
                    args.nnodes = 2
                elif mode == "cp":
                    args.attn_cp_size = 2
                with self.assertRaises(NotImplementedError):
                    Cache._init_mamba_state(inner, kv, args)

    def test_dllm_guard_uses_resolved_algorithm_in_factory_and_wrapper(self):
        module_name = "sglang.srt.mem_cache.unified_cache.components.mamba"
        module = ModuleType(module_name)
        module.MambaComponent = object
        configurations = (
            SimpleNamespace(dllm_algorithm="LowConfidence"),
            SimpleNamespace(dllm_algorithm=None, _resolved_overrides=[
                ("model", {"dllm_algorithm": "LowConfidence"})]),
        )
        for args in configurations:
            with self.subTest(args=args), patch.dict(sys.modules, {
                module_name: module, CONFIG_MODULE.__name__: CONFIG_MODULE,
            }), patch.dict(PRODUCTION, {
                "get_serving": lambda: SimpleNamespace(enable_streaming_session=False),
            }):
                ctx = SimpleNamespace(is_hybrid_ssm=True, is_hybrid_swa=False,
                                      enable_hierarchical_cache=False, server_args=args)
                # Rejection precedes construction/registration of either cache.
                with self.assertRaisesRegex(NotImplementedError, "DLLM scheduling"):
                    PRODUCTION["_flexkv_factory"](ctx)
                with self.assertRaisesRegex(NotImplementedError, "DLLM scheduling"):
                    Cache._init_mamba_state(None, None, args)

    def test_disabled_dllm_keeps_supported_mamba_configuration(self):
        class Component:
            int8_ckpt_pool = None
            _mamba_pool_host = None

        component = Component()
        module_name = "sglang.srt.mem_cache.unified_cache.components.mamba"
        module = ModuleType(module_name)
        module.MambaComponent = Component
        inner = SimpleNamespace(components={"full": object(), "mamba": component},
                                disable=False, enable_mamba_extra_buffer=True)
        kv = SimpleNamespace(mamba_pool=SimpleNamespace(),
                             full_attention_layer_id_mapping={1: 0})
        with patch.dict(sys.modules, {
            module_name: module, CONFIG_MODULE.__name__: CONFIG_MODULE,
        }):
            for args in (SimpleNamespace(), SimpleNamespace(dllm_algorithm=None)):
                self.assertIs(Cache._init_mamba_state(inner, kv, args), component)

    def test_state_groups_reject_unregistered_additional_fields(self):
        pool = SimpleNamespace(_iter_transfer_state_entries=lambda: iter([
            ("additional_state", object(), 0, 3)]))
        with self.assertRaisesRegex(NotImplementedError, "additional_state"):
            PRODUCTION["_mamba_state_groups"](pool)


if __name__ == "__main__":
    unittest.main()
