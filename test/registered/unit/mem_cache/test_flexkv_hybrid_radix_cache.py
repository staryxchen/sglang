import copy
import dataclasses
import importlib.util
import json
import sys
import threading
from array import array
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from sglang.srt.managers.schedule_batch import Req, ReqKvInfo, ScheduleBatch
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
    EvictParams,
    InitLoadBackParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import _namespace_kwargs
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tracking_key(rid, attempt=0):
    return json.dumps([rid, attempt], separators=(",", ":"))


def _load_hybrid_cache_class():
    """Load the wrapper without requiring the optional FlexKV package."""
    module_name = "_flexkv_hybrid_radix_cache_under_test"
    connector_name = "flexkv.integration.sglang.connector"
    connector_stub = ModuleType(connector_name)
    connector_stub.FlexKVConnector = object
    connector_stub.FlexKVHostReleaseShim = object

    module_path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/mem_cache/storage/flexkv/flexkv_hybrid_radix_cache.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        with patch.dict(sys.modules, {connector_name: connector_stub}):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)
    return module.FlexKVHybridRadixCache


FlexKVHybridRadixCache = _load_hybrid_cache_class()


def _load_sibling_test_module(name):
    module_path = Path(__file__).resolve().with_name(f"{name}.py")
    module_name = f"_flexkv_hybrid_{name}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise
    assert Path(module.__file__).resolve() == module_path
    return module


@pytest.mark.parametrize("backend", ["fake", "mooncake"])
@pytest.mark.parametrize(
    "rejected",
    [
        None,
        "flag",
        "window",
        "swa_pool",
        "components",
        "cache_type",
        "disabled",
        "session",
        "encoder",
        "mode",
        "transport",
        "pp",
        "spec",
        "eagle",
    ],
)
def test_final_only_prefill_publish_requires_safe_topology(backend, rejected):
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    inner = MagicMock(spec=UnifiedRadixCache)
    inner.disable = False
    inner.components = {ComponentType.FULL: object()}
    inner.enable_session_radix_cache = False
    pool = SimpleNamespace(request_window=object(), swa_kv_pool=None)
    args = SimpleNamespace(
        enable_encoder_swa_bounded_replay=True,
        disaggregation_mode="prefill",
        disaggregation_transfer_backend=backend,
        pp_size=1,
        speculative_algorithm=None,
    )
    params = SimpleNamespace(is_eagle=False)
    if rejected == "window":
        pool.request_window = None
    elif rejected == "swa_pool":
        pool.swa_kv_pool = object()
    elif rejected == "components":
        inner.components[ComponentType.SWA] = object()
    elif rejected == "cache_type":
        inner = MagicMock()
    elif rejected == "disabled":
        inner.disable = True
    elif rejected == "session":
        inner.enable_session_radix_cache = True
    elif rejected == "encoder":
        args.enable_encoder_swa_bounded_replay = False
    elif rejected == "mode":
        args.disaggregation_mode = "decode"
    elif rejected == "transport":
        args.disaggregation_transfer_backend = "nixl"
    elif rejected == "pp":
        args.pp_size = 2
    elif rejected == "spec":
        args.speculative_algorithm = "DSPARK"
    elif rejected == "eagle":
        params.is_eagle = True
    with envs.SGLANG_DSV41_ENCODER_REPLAY_PREFILL_OPT.override(rejected != "flag"):
        assert FlexKVHybridRadixCache._final_only_prefill_publish_enabled(
            inner, pool, args, params
        ) == (rejected is None)


def _make_final_only_request(backend):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=4))
    pool = ReqToTokenPool(4, 64, "cpu", False)
    allocator = PagedTokenToKVPoolAllocator(
        size=64,
        page_size=4,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=MagicMock(),
        need_sort=False,
    )
    inner = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            tree_components=(ComponentType.FULL,),
            tree_core_backend=backend,
        )
    )
    cache, req, _, _ = _make_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache.token_to_kv_pool_allocator = allocator
    cache.final_only_prefill_publish = True
    cache._store_prefix = MagicMock()
    req.origin_input_ids = array("q", range(12))
    req.refresh_fill_ids()
    req.last_node = inner.root_node_handle()
    req.lock = inner.lock(req.last_node)
    req.kv.req_pool_idx = 0
    req.kv.kv_allocated_len = 12
    slots = allocator.alloc(12)
    cache._alloc_restore_slots.return_value = slots[:4]
    cache.init_load_back(
        InitLoadBackParams(best_match_node=req.last_node, host_hit_length=4, req=req)
    )
    inner.req_to_token_pool.write((0, slice(0, 12)), slots)
    return cache, req, slots


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("finished", [False, True])
def test_final_only_chunks_keep_request_ownership_until_finish_or_abort(
    backend, restored, finished
):
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH
    from sglang.srt.mem_cache.common import release_kv_cache

    cache, req, slots = _make_final_only_request(backend)
    if not restored:
        cache._commit_restore(req)
    inner, allocator = cache._inner_cache, cache.token_to_kv_pool_allocator
    available = allocator.available_size()
    initial_lock = req.lock
    for end in (8, 12):
        req.extend_end = end
        req.kv.kv_committed_len = end
        cache.checkpoint(req, up_to=end)
        req.prefix_len = end
        assert req.kv.cache_protected_len == 0
        assert req.lock is initial_lock
        assert inner.full_evictable_size() + inner.full_protected_size() == 0
        assert allocator.available_size() == available
        assert torch.equal(cache.prefix_device_indices(req), slots[:end])
        assert not cache.has_uncommitted_restore(req)
        assert req.pending_restore_slots is None
        cache._store_prefix.assert_not_called()
    if finished:
        req.finished_reason = FINISH_LENGTH(0)
    else:
        cache.release_aborted_request(req.cache_request_handle)
        assert not cache._aborted_restore_leases
    release_kv_cache(req, cache, checkpoint=finished)
    assert not cache.has_uncommitted_restore(req)
    assert not cache._aborted_restore_leases
    assert req.pending_restore_slots is None
    assert req.lock is None
    assert req.kv.is_kv_released
    if finished:
        assert inner.full_evictable_size() + inner.full_protected_size() == 12
        cache._store_prefix.assert_called_once()
        inner.evict(EvictParams(num_tokens=12))
    else:
        assert inner.full_evictable_size() + inner.full_protected_size() == 0
        cache._store_prefix.assert_not_called()
    assert allocator.available_size() == available + 12
    cache.reset()
    assert allocator.available_size() == available + 12


@pytest.mark.parametrize("entry", ["advance", "checkpoint", "prefix"])
def test_final_only_restore_mismatch_fails_before_private_chunk_mutation(entry):
    cache, req, _ = _make_final_only_request("python")
    req.pending_restore_generation += 1
    with patch.object(cache._inner_cache, "advance_unpublished_req") as advance:
        with pytest.raises(RuntimeError, match="restore lease mismatch"):
            if entry == "advance":
                cache.advance_unpublished_req(req)
            elif entry == "checkpoint":
                cache.checkpoint(req, up_to=8)
            else:
                cache.prefix_device_indices(req)
        advance.assert_not_called()
    cache.reset()


@pytest.mark.parametrize("supported", [False, True])
@pytest.mark.parametrize("extra_key,cache_salt", [("lora-a", None), (None, "tenant-a")])
def test_namespaced_lookup_requires_connector_support(extra_key, cache_salt, supported):
    cache, req, _, _ = _make_layerwise_restore()
    result = MatchResult(
        device_prefix_len=0,
        last_device_node=req.last_node,
        last_host_node=req.last_node,
        best_match_node=req.last_node,
    )
    cache._inner_cache.match_prefix.return_value = result
    cache.flexkv_connector.lookup_kv.return_value = (7, 4)
    cache.flexkv_connector.supports_cache_namespace = supported
    key = RadixKey(array("q", range(4)), extra_key=extra_key, cache_salt=cache_salt)

    assert cache.match_prefix(MatchPrefixParams(key=key, req=req)).host_hit_length == (
        4 if supported else 0
    )
    if supported:
        assert (
            cache.flexkv_connector.lookup_kv.call_args.kwargs["namespace"]
            == _namespace_kwargs(cache.flexkv_connector, extra_key, cache_salt)[
                "namespace"
            ]
        )
    else:
        cache.flexkv_connector.lookup_kv.assert_not_called()


@pytest.mark.parametrize("extra_key,cache_salt", [("lora-a", None), (None, "tenant-a")])
def test_namespaced_store_does_not_publish_unscoped_host_kv(extra_key, cache_salt):
    cache, req, _, _ = _make_layerwise_restore()
    req.extra_key, req.cache_salt = extra_key, cache_salt
    cache._inner_cache.is_root.return_value = True

    cache._store_prefix(req, [1, 2, 3, 4])

    cache._inner_cache.match_prefix.assert_not_called()
    cache.flexkv_connector.submit_store_kv_batch.assert_not_called()


def test_pool_accounting_delegates_to_inner_cache():
    inner = MagicMock()
    inner.is_root.return_value = False
    inner.evictable_size.return_value = 1280
    inner.full_evictable_size.return_value = 1024
    inner.swa_evictable_size.return_value = 256
    inner.protected_size.return_value = 640
    inner.full_protected_size.return_value = 512
    inner.swa_protected_size.return_value = 128

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner

    assert cache.evictable_size() == 1280
    assert cache.full_evictable_size() == 1024
    assert cache.swa_evictable_size() == 256
    assert cache.protected_size() == 640
    assert cache.full_protected_size() == 512
    assert cache.swa_protected_size() == 128


@pytest.mark.parametrize(
    "method, args",
    [
        ("resolve_node_handle", (17,)),
        ("root_node_handle", ("tenant",)),
        ("is_root", (17,)),
        ("is_backuped", (17,)),
        ("get_last_hash_value", (17,)),
        ("get_prefix_hash_values", (17,)),
        ("rotation_base_of", (17,)),
        ("dfs_weight_order", ([17, 23],)),
        ("evict_for_alloc", (object(),)),
        ("swa_transient_size", ()),
        ("swa_retain_floor", (object(),)),
    ],
)
def test_unified_node_and_allocator_protocols_delegate_to_inner_cache(method, args):
    # BasePrefixCache defaults would shadow __getattr__ forwarding to the
    # NodeId-based UnifiedRadixCache.
    inner = MagicMock()
    expected = object()
    getattr(inner, method).return_value = expected
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache.flexkv_connector = MagicMock()

    assert getattr(cache, method)(*args) is expected

    getattr(inner, method).assert_called_once_with(*args)
    inner.evict.assert_not_called()
    cache.flexkv_connector.check_completed_stores.assert_not_called()


def test_evict_does_not_poll_cross_rank_store_completion():
    inner = MagicMock()
    inner.is_root.return_value = False
    result = object()
    inner.evict.return_value = result
    connector = MagicMock()
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache.flexkv_connector = connector
    params = object()

    assert cache.evict(params) is result

    inner.evict.assert_called_once_with(params)
    connector.check_completed_stores.assert_not_called()


def test_scheduler_hook_polls_cross_rank_store_completion():
    connector = MagicMock()
    connector.check_completed_stores.return_value = []
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.flexkv_connector = connector
    cache._node_lock = threading.Lock()
    cache._inflight_store_nodes = {}
    cache.device = "cpu"
    cache._init_store_state()
    connector.sync_ready_store_rids.return_value = []

    cache.check_hicache_events()

    connector.check_completed_stores.assert_called_once_with()
    connector.drain_launched_loads.assert_called_once_with()


def test_restored_swa_tail_marks_older_prefix_as_evicted_before_cache_insert():
    inner = MagicMock()
    inner.is_root.return_value = False
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._load_markers = {}
    req = SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        kv=ReqKvInfo(),
        _flexkv_swa_evicted_seqlen=10240,
        finished=lambda: False,
    )

    cache.checkpoint(req, up_to=10496)

    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 10240
    assert not hasattr(req, "_flexkv_swa_evicted_seqlen")
    inner.checkpoint.assert_called_once()


def test_prefix_device_indices_appends_pending_restore_slots():
    """Pure L3 hit: tree path is empty until checkpoint; alloc must see restore."""
    root = object()
    empty = torch.empty((0,), dtype=torch.int64)
    device_path = torch.tensor([10, 11, 12, 13], dtype=torch.int64)
    restored = torch.tensor([20, 21, 22, 23], dtype=torch.int64)

    inner = MagicMock()
    inner.path_device_indices.side_effect = lambda node: (
        device_path if node is not root else empty
    )

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache.device = torch.device("cpu")
    cache.req_to_token_pool = SimpleNamespace(_cpu_kv_slots=None)

    # Pure storage / Mooncake hit: device prefix 0, restore owns the prefix.
    pure_l3 = SimpleNamespace(
        rid="pure-l3",
        last_node=root,
        prefix_len=4,
        pending_restore_slots=restored,
        _flexkv_uncached_restore=True,
        kv=SimpleNamespace(cache_protected_len=0),
    )
    assert torch.equal(cache.prefix_device_indices(pure_l3), restored)

    # Partial device hit + host restore.
    mixed = SimpleNamespace(
        rid="mixed",
        last_node=object(),
        prefix_len=8,
        pending_restore_slots=restored,
        _flexkv_uncached_restore=True,
        kv=SimpleNamespace(cache_protected_len=4),
    )
    assert torch.equal(
        cache.prefix_device_indices(mixed),
        torch.cat([device_path, restored]),
    )

    # No pending restore: path alone must satisfy prefix_len.
    device_only = SimpleNamespace(
        rid="device-only",
        last_node=object(),
        prefix_len=4,
        pending_restore_slots=None,
        kv=SimpleNamespace(cache_protected_len=4),
    )
    assert torch.equal(cache.prefix_device_indices(device_only), device_path)


def test_restore_lease_blocks_duplicate_lookup_until_cache_commit():
    node = object()
    inner_match = MatchResult(
        device_prefix_len=4,
        last_device_node=node,
        last_host_node=node,
        best_match_node=node,
    )
    inner = MagicMock()
    inner.is_root.return_value = False
    inner.match_prefix.return_value = inner_match

    restored = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    allocator = MagicMock()
    connector = MagicMock()
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = False
    connector.lookup_kv.return_value = (7, 4)
    connector.retrieve_kv.return_value = 4

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = inner
    cache.token_to_kv_pool_allocator = allocator
    cache.flexkv_connector = connector
    cache.disable = False
    cache.page_size = 4
    cache.device = torch.device("cpu")
    cache._load_markers = {}
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._alloc_restore_slots = MagicMock(return_value=restored)
    cache.supports_swa = MagicMock(return_value=False)

    req = SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        prefix_len=inner_match.device_prefix_len,
        last_node=node,
        kv=ReqKvInfo(cache_protected_len=4),
        pending_restore_generation=None,
        pending_restore_slots=None,
        finished=lambda: False,
    )
    key = RadixKey(array("q", range(8)), extra_key=None)
    params = MatchPrefixParams(key=key, req=req)

    first_match = cache.match_prefix(params)
    loaded_length, _ = cache.init_load_back(
        InitLoadBackParams(
            best_match_node=first_match.best_match_node,
            host_hit_length=first_match.host_hit_length,
            req=req,
        )
    )

    assert loaded_length == restored.numel()
    assert cache.has_uncommitted_restore(req)
    assert req.pending_restore_generation == 0
    assert req.pending_restore_slots is restored
    lease = cache._restore_leases[_tracking_key(req.rid)]

    # Even a device-only match could overwrite the caller's restored prefix.
    with pytest.raises(RuntimeError, match="prefix rematch before restore commit"):
        cache.match_prefix(params)
    inner.match_prefix.assert_called_once_with(params)
    connector.lookup_kv.assert_called_once()
    assert _tracking_key(req.rid) not in cache._load_markers

    # init_load_back still fails loud: it allocates and starts a DMA, so a
    # second restore would leave two writers on one region.
    with pytest.raises(RuntimeError, match="load-back before restore commit"):
        cache.init_load_back(
            InitLoadBackParams(
                best_match_node=first_match.best_match_node,
                host_hit_length=first_match.host_hit_length,
                req=req,
            )
        )
    connector.release_pending.assert_not_called()
    cache._alloc_restore_slots.assert_called_once()
    connector.retrieve_kv.assert_called_once()
    # Neither duplicate entry point disturbed the active lease.
    assert cache._restore_leases[_tracking_key(req.rid)] is lease
    assert req.pending_restore_slots is restored

    cache.checkpoint(req, up_to=8)

    assert not cache.has_uncommitted_restore(req)
    assert req._flexkv_uncached_restore is False
    assert req.pending_restore_generation is None
    assert req.pending_restore_slots is None


def test_partial_synchronous_restore_is_freed_in_full():
    restored = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    allocator = MagicMock()
    connector = MagicMock()
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = False
    connector.retrieve_kv.return_value = 2

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.token_to_kv_pool_allocator = allocator
    cache.flexkv_connector = connector
    cache.device = torch.device("cpu")
    cache._load_markers = {
        _tracking_key("request"): SimpleNamespace(device_length=0),
    }
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._alloc_restore_slots = MagicMock(return_value=restored)

    req = SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        last_node=object(),
    )
    loaded_length, _ = cache.init_load_back(
        InitLoadBackParams(best_match_node=req.last_node, host_hit_length=4, req=req)
    )

    assert loaded_length == 0
    allocator.free.assert_called_once_with(restored)
    assert not cache.has_uncommitted_restore(req)
    assert req.pending_restore_generation is None
    assert req.pending_restore_slots is None


def test_restore_launch_exception_is_retained_until_safe_reset():
    restored = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    allocator = MagicMock()
    connector = MagicMock()
    connector.enable_layerwise = True
    connector.start_load_kv_layerwise.side_effect = RuntimeError("launch failed")

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.token_to_kv_pool_allocator = allocator
    cache.flexkv_connector = connector
    cache.device = torch.device("cpu")
    cache._load_markers = {
        _tracking_key("request"): SimpleNamespace(device_length=0),
    }
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._alloc_restore_slots = MagicMock(return_value=restored)

    req = SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        last_node=object(),
    )
    with pytest.raises(RuntimeError, match="launch failed"):
        cache.init_load_back(
            InitLoadBackParams(
                best_match_node=req.last_node,
                host_hit_length=4,
                req=req,
            )
        )

    allocator.free.assert_not_called()
    assert cache.has_uncommitted_restore(req)
    assert req.pending_restore_slots is restored




def _forwarding_connector():
    """FlexKV main connector shape: an explicit ``namespace=None`` parameter
    forwarded verbatim to the KV manager (taco-project/FlexKV b77b125)."""
    connector = MagicMock(
        spec=[
            "kv_manager",
            "release_pending",
            "sync_ready_store_rids",
            "submit_store_kv_batch",
            "poll_store_kv_batch",
        ]
    )
    connector.kv_manager = MagicMock()
    connector.supports_cache_namespace = True
    kv_manager = connector.kv_manager

    def lookup_kv(
        token_ids,
        token_mask,
        rid=None,
        sglang_req_id=None,
        namespace=None,
        *,
        cpu_only=None,
    ):
        kv_manager.get_match(
            token_ids=token_ids,
            token_mask=token_mask,
            namespace=namespace,
            cpu_only=cpu_only,
        )
        return 17, int(token_mask.sum())

    def submit_store_kv_batch(stores):
        for store in stores:
            kv_manager.put_match(
                token_ids=store["token_ids"], namespace=store["namespace"]
            )
        return [18] * len(stores)

    connector.lookup_kv = lookup_kv
    connector.submit_store_kv_batch = submit_store_kv_batch
    connector.poll_store_kv_batch.side_effect = lambda handle: handle
    connector.sync_ready_store_rids.side_effect = lambda rids, **_: rids
    return connector


@pytest.mark.parametrize(
    "extra_key,cache_salt", [(None, "tenant-a"), (None, "tenant-b"), ("lora", None)]
)
def test_forwarding_connector_scopes_hybrid_lookup_and_store(extra_key, cache_salt):
    cache, req, _, _ = _make_layerwise_restore()
    connector = _forwarding_connector()
    cache.flexkv_connector = connector
    cache.page_size = 4
    cache._store_generation = 0
    req.extra_key, req.cache_salt = extra_key, cache_salt
    expected = _namespace_kwargs(connector, extra_key, cache_salt)["namespace"]
    inner = cache._inner_cache
    store_node = object()
    store_indices = torch.arange(4, dtype=torch.int64)
    inner.is_root.return_value = False
    inner.is_eagle = False
    inner.match_prefix.side_effect = [
        MatchResult(
            device_prefix_len=0,
            last_device_node=req.last_node,
            last_host_node=req.last_node,
            best_match_node=req.last_node,
        ),
        SimpleNamespace(
            last_device_node=store_node,
            device_prefix_len=4,
        ),
    ]
    inner.path_device_indices.return_value = store_indices
    inner.inc_lock_ref.return_value = SimpleNamespace(to_dec_params=lambda: None)
    key = RadixKey(array("q", range(4)), extra_key, cache_salt=cache_salt)

    assert cache.match_prefix(MatchPrefixParams(key=key, req=req)).host_hit_length == 4
    cache._store_prefix(req, [0, 1, 2, 3])
    cache._launch_pending_stores()

    lookup = connector.kv_manager.get_match.call_args.kwargs["namespace"]
    store = connector.kv_manager.put_match.call_args.kwargs["namespace"]
    assert lookup == store == expected
    assert expected is not None


def test_reset_drains_flexkv_before_releasing_inner_slots():
    calls = MagicMock()
    connector = MagicMock()
    inner = MagicMock()
    inner.is_root.return_value = False
    calls.attach_mock(connector, "connector")
    calls.attach_mock(inner, "inner")

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.flexkv_connector = connector
    cache._inner_cache = inner
    cache._load_markers = {}
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._node_lock = threading.Lock()
    cache._inflight_store_nodes = {}
    cache.device = "cpu"
    cache._init_store_state()

    cache.reset()

    assert calls.mock_calls[:2] == [
        call.connector.reset(),
        call.inner.reset(),
    ]


def test_reset_frees_uncommitted_restore_after_connector_drain():
    calls = MagicMock()
    connector = MagicMock()
    allocator = MagicMock()
    inner = MagicMock()
    inner.is_root.return_value = False
    calls.attach_mock(connector, "connector")
    calls.attach_mock(allocator, "allocator")
    calls.attach_mock(inner, "inner")
    restored = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    req = SimpleNamespace(
        rid="request",
        cache_request_handle=CacheRequestHandle("request", 0),
        pending_restore_generation=0,
        pending_restore_slots=restored,
        _flexkv_uncached_restore=True,
    )

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.flexkv_connector = connector
    cache.token_to_kv_pool_allocator = allocator
    cache._inner_cache = inner
    cache._load_markers = {}
    cache._aborted_restore_leases = {}
    cache._restore_leases = {
        _tracking_key("request"): SimpleNamespace(
            generation=0,
            rid=_tracking_key(req.rid),
            req=req,
            device_indices=restored,
        ),
    }
    cache._restore_generation = 1
    cache._node_lock = threading.Lock()
    cache._inflight_store_nodes = {}
    cache.device = "cpu"
    cache._init_store_state()

    cache.reset()

    assert calls.mock_calls[:3] == [
        call.connector.reset(),
        call.allocator.free(restored),
        call.inner.reset(),
    ]
    assert req.pending_restore_generation is None
    assert req.pending_restore_slots is None
    assert req._flexkv_uncached_restore is False


def test_page_size_one_restore_requests_swa_for_the_full_hit():
    allocator = MagicMock()
    restored_slots = torch.arange(8, dtype=torch.int64)
    allocator.alloc.side_effect = [None, restored_slots]

    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.page_size = 1
    cache.token_to_kv_pool_allocator = allocator
    cache.supports_swa = MagicMock(return_value=True)
    req = SimpleNamespace()

    with patch(
        "sglang.srt.mem_cache.common.evict_from_tree_cache"
    ) as evict_from_tree_cache:
        result = cache._alloc_restore_slots(req, host_hit_length=8)

    assert result is restored_slots
    evict_from_tree_cache.assert_called_once_with(cache, 8, swa_num_tokens=8)


def _make_layerwise_restore(loaded=4):
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache._inner_cache = MagicMock()
    cache.token_to_kv_pool_allocator = MagicMock()
    cache.flexkv_connector = MagicMock()
    cache.flexkv_connector.enable_layerwise = True
    cache.flexkv_connector.defer_retrieve_wait = False
    cache.flexkv_connector._uses_pp_stage_mapping.return_value = False
    cache.flexkv_connector._sync_ctx.needs_sync_without_pp = False
    cache.flexkv_connector.start_load_kv_layerwise.return_value = (loaded, 0)
    cache.device = torch.device("cpu")
    cache.disable = False
    cache.page_size = 4
    cache.supports_swa = lambda: False
    cache._load_markers = {_tracking_key("request"): SimpleNamespace(device_length=0)}
    cache._restore_leases = {}
    cache._aborted_restore_leases = {}
    cache._restore_generation = 0
    cache._node_lock = threading.Lock()
    cache._inflight_store_nodes = {}
    cache._init_store_state()
    cache._store_generation = 0
    restored = torch.arange(20, 24, dtype=torch.int64)
    cache._alloc_restore_slots = MagicMock(return_value=restored)
    req = Req("request", "", array("q", range(4)), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    req.last_node = object()
    req.kv.kv_committed_len = 4
    params = InitLoadBackParams(
        best_match_node=req.last_node, host_hit_length=4, req=req
    )
    return cache, req, params, restored


@pytest.mark.parametrize("mamba", [False, True])
@pytest.mark.parametrize(
    "rejected", [None, "layerwise", "validation", "snapshots", "remote", "env"]
)
def test_batch_restore_constructor_requires_every_mapping_capability(monkeypatch, rejected, mamba):
    connector = MagicMock()
    connector.enable_layerwise = rejected != "layerwise"
    connector.validates_batched_restore_destinations = rejected != "validation"
    connector._batch_mapping_snapshots = rejected != "snapshots"
    connector._sync_ctx.should_send_slot_mapping_to_remote = rejected == "remote"
    connector._sync_ctx.needs_sync = mamba
    connector._sync_ctx.needs_sync_without_pp = False
    connector._sync_ctx.all_reduce_min.side_effect = AssertionError("unexpected PP collective")
    connector.has_mamba = mamba
    connector.cache_config.tokens_per_block = 4
    component = SimpleNamespace(mamba_checkpoint_grid=4)
    inner = SimpleNamespace(
        components={ComponentType.MAMBA: component} if mamba else {},
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=MagicMock(),
        page_size=4,
        disable=False,
        device="cpu",
    )
    monkeypatch.setenv("FLEXKV_BATCH_LAYERWISE_RESTORE", "0" if rejected == "env" else "1")
    with (
        patch.dict(
            FlexKVHybridRadixCache.__init__.__globals__,
            {"FlexKVConnector": MagicMock(return_value=connector),
             "FlexKVHostReleaseShim": MagicMock(), "_mamba_state_groups": lambda pool: []},
        ),
        patch.object(FlexKVHybridRadixCache, "_final_only_prefill_publish_enabled", return_value=False),
        patch.object(FlexKVHybridRadixCache, "_flexkv_stores_swa", False),
        patch.object(FlexKVHybridRadixCache, "_install_store_move_gate"),
        patch.object(FlexKVHybridRadixCache, "_configure_prefetch_window"),
        patch.object(FlexKVHybridRadixCache, "_init_mamba_state", return_value=component),
    ):
        cache = FlexKVHybridRadixCache(
            params=SimpleNamespace(is_eagle=False),
            inner_cache=inner,
            model_config=None,
            server_args=SimpleNamespace(speculative_algorithm=None),
            tp_rank=0,
            dp_rank=None,
            pp_rank=0,
            attn_cp_rank=0,
        )
    assert cache._batch_restore_mappings == (rejected is None)
    assert cache._pending_layerwise_restore_rids == []
    assert cache._cpu_owned_pages is None


def _make_batched_layerwise_restore(loaded=4):
    cache, req, params, slots = _make_layerwise_restore(loaded)
    cache._batch_restore_mappings = True
    cache._pending_layerwise_restore_rids = []
    cache._restore_reuse_events = ()
    cache.flexkv_connector._sync_ctx.needs_sync = False
    return cache, req, params, slots


@pytest.mark.parametrize("owned", [False, True])
def test_batched_restore_fences_then_flushes_old_slot_before_activation(owned):
    cache, req, params, slots = _make_batched_layerwise_restore()
    order = []
    if owned:
        slots._flexkv_writable_restore_pages = True
        slots._flexkv_restore_reuse_generation = 17
        cache._cpu_owned_pages = SimpleNamespace(
            wait_for_restore_write=lambda generation: order.append(("fence", generation))
        )
    else:
        cache._restore_reuse_events = (
            SimpleNamespace(synchronize=lambda: order.append(("fence", "schedule"))),
            SimpleNamespace(synchronize=lambda: order.append(("fence", "forward"))),
        )
    connector = cache.flexkv_connector
    connector.flush_layerwise_loads.side_effect = lambda rids: order.append(("flush", list(rids)))
    connector.seal_layerwise_batch.side_effect = lambda: order.append(("seal", 5)) or 5
    connector.activate_layerwise_consumer.side_effect = lambda slot: order.append(("activate", slot))
    assert cache.init_load_back(params) == (4, req.last_node)
    rid = _tracking_key(req.rid)
    connector.start_load_kv_layerwise.assert_called_once_with(rid, slots, defer_launch=True)
    assert cache._pending_layerwise_restore_rids == [rid]
    assert cache.has_uncommitted_restore(req)
    assert order == []
    slot = cache.ready_to_load_host_cache()
    assert slot == 5
    assert cache._pending_layerwise_restore_rids == []
    connector.activate_layerwise_consumer.assert_not_called()
    cache.set_layerwise_consumer(slot)
    fences = [("fence", 17)] if owned else [("fence", "schedule"), ("fence", "forward")]
    assert order == fences + [("flush", [rid]), ("seal", 5), ("activate", 5)]
    assert cache._restore_leases[rid].device_indices is slots
    cache.token_to_kv_pool_allocator.free.assert_not_called()


def test_empty_batched_restore_still_flushes_before_old_slot_seal():
    cache, _, _, _ = _make_batched_layerwise_restore()
    calls = MagicMock()
    calls.attach_mock(cache.flexkv_connector, "connector")
    cache.flexkv_connector.seal_layerwise_batch.return_value = 3
    assert cache.ready_to_load_host_cache() == 3
    assert calls.mock_calls == [call.connector.flush_layerwise_loads([]), call.connector.seal_layerwise_batch()]
    cache.flexkv_connector.activate_layerwise_consumer.assert_not_called()


@pytest.mark.parametrize("failure", ["ack", "owner-fence", "event-fence", "missing-lease"])
def test_batch_restore_failure_retains_pending_list_and_lease_without_sealing(failure):
    cache, req, params, slots = _make_batched_layerwise_restore()
    cache.init_load_back(params)
    rid = _tracking_key(req.rid)
    pending = cache._pending_layerwise_restore_rids
    lease = cache._restore_leases[rid]
    if failure == "ack":
        cache.flexkv_connector.flush_layerwise_loads.side_effect = RuntimeError("ACK uncertain")
        message = "ACK uncertain"
    elif failure == "owner-fence":
        slots._flexkv_writable_restore_pages = True
        slots._flexkv_restore_reuse_generation = 9
        cache._cpu_owned_pages = SimpleNamespace(
            wait_for_restore_write=MagicMock(side_effect=RuntimeError("owner fence failed"))
        )
        message = "owner fence failed"
    elif failure == "event-fence":
        cache._restore_reuse_events = (SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError("event fence failed"))),)
        message = "event fence failed"
    else:
        del cache._restore_leases[rid]
        message = "lost its allocation lease"
    with pytest.raises(RuntimeError, match=message):
        cache.ready_to_load_host_cache()
    assert cache._pending_layerwise_restore_rids is pending
    assert pending == [rid]
    if failure != "missing-lease":
        assert cache._restore_leases[rid] is lease
        assert req.pending_restore_slots is slots
    if failure != "ack":
        cache.flexkv_connector.flush_layerwise_loads.assert_not_called()
    cache.flexkv_connector.seal_layerwise_batch.assert_not_called()
    cache.flexkv_connector.activate_layerwise_consumer.assert_not_called()
    cache.token_to_kv_pool_allocator.free.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["owner", "event", "missing-lease", "peer", "empty-peer", "vote"]
)
def test_batch_restore_readiness_vote_prevents_asymmetric_flush(failure):
    cache, req, params, slots = _make_batched_layerwise_restore()
    if failure != "empty-peer":
        cache.init_load_back(params)
    rid = _tracking_key(req.rid)
    pending = cache._pending_layerwise_restore_rids
    lease = cache._restore_leases.get(rid)
    sync = cache.flexkv_connector._sync_ctx
    sync.needs_sync = True
    sync.all_reduce_min.return_value = 0
    expected_vote = 1
    if failure == "owner":
        slots._flexkv_restore_reuse_generation = 17
        cache._cpu_owned_pages = SimpleNamespace(
            wait_for_restore_write=MagicMock(side_effect=RuntimeError("owner fence failed"))
        )
        expected_vote = 0
        message = "owner fence failed"
    elif failure == "event":
        cache._restore_reuse_events = (
            SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError("event fence failed"))),
        )
        expected_vote = 0
        message = "event fence failed"
    elif failure == "missing-lease":
        del cache._restore_leases[rid]
        expected_vote = 0
        message = "lost its allocation lease"
    elif failure == "vote":
        sync.all_reduce_min.side_effect = RuntimeError("readiness vote failed")
        message = "readiness vote failed"
    else:
        message = "Another rank rejected"
    with pytest.raises(RuntimeError, match=message):
        cache.ready_to_load_host_cache()
    sync.all_reduce_min.assert_called_once_with(expected_vote)
    assert cache._pending_layerwise_restore_rids is pending
    assert pending == ([] if failure == "empty-peer" else [rid])
    if lease is not None and failure != "missing-lease":
        assert cache._restore_leases[rid] is lease
        assert req.pending_restore_slots is slots
    cache.flexkv_connector.flush_layerwise_loads.assert_not_called()
    cache.flexkv_connector.seal_layerwise_batch.assert_not_called()
    cache.flexkv_connector.activate_layerwise_consumer.assert_not_called()
    cache.token_to_kv_pool_allocator.free.assert_not_called()


def test_batch_restore_readiness_vote_follows_fences_and_precedes_flush():
    cache, req, params, slots = _make_batched_layerwise_restore()
    cache.init_load_back(params)
    order = []
    cache._restore_reuse_events = (
        SimpleNamespace(synchronize=lambda: order.append("fence")),
    )
    sync = cache.flexkv_connector._sync_ctx
    sync.needs_sync = True
    sync.all_reduce_min.side_effect = lambda ready: order.append(("ready", ready)) or ready
    cache.flexkv_connector.flush_layerwise_loads.side_effect = lambda rids: order.append(("flush", list(rids)))
    cache.flexkv_connector.seal_layerwise_batch.side_effect = lambda: order.append("seal") or 5
    assert cache.ready_to_load_host_cache() == 5
    assert order == ["fence", ("ready", 1), ("flush", [_tracking_key(req.rid)]), "seal"]
    assert cache._pending_layerwise_restore_rids == []
    assert cache._restore_leases[_tracking_key(req.rid)].device_indices is slots
    cache.token_to_kv_pool_allocator.free.assert_not_called()


def test_writable_queue_restore_skips_unrelated_reuse_event_fence():
    cache, req, params, slots = _make_batched_layerwise_restore()
    slots._flexkv_writable_restore_pages = True
    event = SimpleNamespace(synchronize=MagicMock(side_effect=RuntimeError("unrelated pending forward")))
    cache._restore_reuse_events = (event,)
    cache.init_load_back(params)
    cache.ready_to_load_host_cache()
    event.synchronize.assert_not_called()
    cache.flexkv_connector.flush_layerwise_loads.assert_called_once_with([_tracking_key(req.rid)])
    assert cache._restore_reuse_events == (event,)


@pytest.mark.parametrize("loaded", [0, 2, 4])
def test_deferred_restore_tracks_only_accepted_nonzero_mappings(loaded):
    cache, req, params, slots = _make_batched_layerwise_restore(loaded)
    if loaded == 2:
        with pytest.raises(RuntimeError, match="Unexpected layerwise restore length"):
            cache.init_load_back(params)
    else:
        assert cache.init_load_back(params)[0] == loaded
    assert cache._pending_layerwise_restore_rids == ([] if loaded == 0 else [_tracking_key(req.rid)])
    assert cache.has_uncommitted_restore(req) == (loaded != 0)
    if loaded:
        cache.token_to_kv_pool_allocator.free.assert_not_called()
    else:
        cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)


def test_default_wrapper_restores_without_deferred_sdk_keyword():
    cache, req, params, slots = _make_layerwise_restore()
    assert cache._batch_restore_mappings is False
    cache.init_load_back(params)
    cache.flexkv_connector.start_load_kv_layerwise.assert_called_once_with(_tracking_key(req.rid), slots)
    cache.ready_to_load_host_cache()
    cache.flexkv_connector.flush_layerwise_loads.assert_not_called()
    cache.flexkv_connector.seal_layerwise_batch.assert_called_once_with()


@pytest.mark.parametrize("outcome", ["success", "failed", "timeout", "unknown-ack"])
def test_wrapper_nonlayerwise_actual_connector_retains_lease_until_complete_drain(outcome):
    sdk = pytest.importorskip("flexkv.integration.sglang.connector")
    cache, req, params, slots = _make_layerwise_restore()
    rid = _tracking_key(req.rid)
    connector = sdk.FlexKVConnector.__new__(sdk.FlexKVConnector)
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = True
    connector._pending_lookups = {rid: 7}
    connector._pending_retrieves = []
    connector._retrieve_launch_error = None
    connector._sync_ctx = SimpleNamespace(
        is_sync_leader=True, needs_sync=False, should_send_slot_mapping_to_remote=False
    )
    connector.kv_manager = MagicMock()
    connector.kv_manager.launch.side_effect = lambda **kwargs: kwargs["task_ids"]
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="success")}
    connector._pop_context = MagicMock(return_value=None)
    connector._restore_slot_mappings = MagicMock(side_effect=lambda indices: (indices, None))
    connector._log_cache_op = MagicMock()
    connector.cancel_prefetch = MagicMock()
    cache.flexkv_connector = connector
    cache._inner_cache.ready_to_load_host_cache.return_value = -1
    if outcome == "unknown-ack":
        connector.kv_manager.launch.return_value = []
        connector.kv_manager.launch.side_effect = None
        with pytest.raises(RuntimeError, match="Invalid non-layerwise launch ACK"):
            cache.init_load_back(params)
    else:
        assert cache.init_load_back(params)[0] == 4
    lease = cache._restore_leases[rid]
    assert lease.device_indices is slots
    assert connector._pending_retrieves[0].mapping_source is slots
    with pytest.raises(RuntimeError, match="unknown launch|not been completely drained"):
        cache.release_aborted_request(req.cache_request_handle)
    assert cache._restore_leases[rid] is lease
    cache.token_to_kv_pool_allocator.free.assert_not_called()
    connector.cancel_prefetch.assert_not_called()
    if outcome == "unknown-ack":
        with pytest.raises(RuntimeError, match="unknown launch"):
            cache.ready_to_load_host_cache()
        assert connector._pending_retrieves
        assert cache._restore_leases[rid] is lease
        cache.token_to_kv_pool_allocator.free.assert_not_called()
        return
    connector.kv_manager.wait.return_value = {7: SimpleNamespace(status=outcome)}
    if outcome == "timeout":
        for _ in range(2):
            with pytest.raises(RuntimeError, match="not completely drained"):
                cache.ready_to_load_host_cache()
            assert connector._pending_retrieves
            assert cache._restore_leases[rid] is lease
            with pytest.raises(RuntimeError, match="not been completely drained"):
                cache.release_aborted_request(req.cache_request_handle)
            cache.token_to_kv_pool_allocator.free.assert_not_called()
        connector.kv_manager.wait.return_value = {7: SimpleNamespace(status="success")}
    if outcome == "failed":
        with pytest.raises(RuntimeError, match="restore did not complete"):
            cache.ready_to_load_host_cache()
    else:
        assert cache.ready_to_load_host_cache() == -1
    assert connector._pending_retrieves == []
    assert cache._restore_leases[rid] is lease
    cache.token_to_kv_pool_allocator.free.assert_not_called()
    for invocation in connector.kv_manager.wait.call_args_list:
        assert invocation.kwargs == {"timeout": 30.0, "completely": True}
    cache.release_aborted_request(req.cache_request_handle)
    assert rid not in cache._restore_leases
    assert cache._aborted_restore_leases[lease.generation] is lease
    cache.token_to_kv_pool_allocator.free.assert_not_called()
    cache._free_uncommitted_restores()
    cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)
    assert cache._aborted_restore_leases == {}


@pytest.mark.parametrize("owned", [False, True])
@pytest.mark.parametrize("rejected", ["batch", "stream", "allocator"])
def test_cpu_restore_activation_rejection_never_installs_owner(owned, rejected):
    cache, _, _, _ = _make_batched_layerwise_restore()
    cache.req_to_token_pool = object()
    cache._restore_forward_stream = object() if rejected != "stream" else None
    cache._batch_restore_mappings = rejected != "batch"
    cache._inner_cache.tree_core = object()
    allocator = cache.token_to_kv_pool_allocator
    allocator.enable_cpu_restore_pages.return_value = False
    allocator.enable_cpu_owned_pages.return_value = False
    assert cache.enable_cpu_restore_pages(owned=owned) is None
    assert cache._cpu_owned_pages is None
    assert cache._cpu_restore_allocator is None
    if rejected != "allocator" or owned:
        allocator.enable_cpu_restore_pages.assert_not_called()
        allocator.enable_cpu_owned_pages.assert_not_called()


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("swa", [False, True])
def test_owned_restore_activation_requires_python_tree_and_supported_components(backend, swa):
    helpers = _load_sibling_test_module("test_rust_tree_core_integration")
    inner, _ = helpers._swa_cache(window=4, page_size=4, backend=backend)
    cache, _, _, _ = _make_batched_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache._restore_forward_stream = object()
    cache.supports_swa = lambda: swa
    allocator = cache.token_to_kv_pool_allocator
    owner = SimpleNamespace(metadata=object())
    allocator._cpu_owned_pages = owner
    allocator.enable_cpu_owned_pages.return_value = True
    result = cache.enable_cpu_restore_pages(owned=True)
    enabled = backend == "python" and swa
    assert (result is allocator) == enabled
    assert (cache._cpu_owned_pages is owner) == enabled
    if enabled:
        allocator.enable_cpu_owned_pages.assert_called_once_with(cache._restore_forward_stream, cache.req_to_token_pool)
        assert inner.tree_core._cpu_kv_slots is owner.metadata
    else:
        allocator.enable_cpu_owned_pages.assert_not_called()


@pytest.mark.parametrize("owned", [False, True])
def test_real_cpu_allocator_refuses_platform_activation_without_mutation(owned):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    allocator = PagedTokenToKVPoolAllocator(
        size=32, page_size=4, dtype=torch.bfloat16, device="cpu", kvcache=MagicMock(), need_sort=True
    )
    rows = ReqToTokenPool(2, 16, "cpu", False)
    pages = allocator.free_pages.clone()
    if owned:
        assert allocator.enable_cpu_owned_pages(object(), rows) is False
    else:
        assert allocator.enable_cpu_restore_pages(object()) is False
    assert allocator._cpu_owned_pages is None
    assert allocator._cpu_restore_pages is None
    assert rows._cpu_kv_slots is None
    assert torch.equal(allocator.free_pages, pages)
    assert allocator.available_size() == 32


@pytest.mark.parametrize("prefix_length", [0, 3, 4])
def test_real_request_row_lastloc_and_prefix_clone_preserve_cpu_metadata(prefix_length):
    from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    allocator = PagedTokenToKVPoolAllocator(
        size=32, page_size=4, dtype=torch.bfloat16, device="cpu", kvcache=MagicMock(), need_sort=False
    )
    rows = ReqToTokenPool(2, 16, "cpu", False)
    metadata = CpuSlotMetadata()
    rows._cpu_kv_slots = metadata
    slots = allocator.alloc(4)
    rows.write((0, slice(0, 4)), slots)
    cache, req, _, _ = _make_layerwise_restore()
    cache.req_to_token_pool = rows
    cache.token_to_kv_pool_allocator = allocator
    cache.final_only_prefill_publish = True
    cache._absent_last_loc = None
    req.kv.req_pool_idx = 0
    req.kv.kv_committed_len = req.kv.kv_allocated_len = 4
    req.prefix_len = prefix_length
    snapshot = cache.prefix_device_indices(req)
    expected = slots[:prefix_length].clone()
    assert snapshot.dtype == torch.int64
    assert torch.equal(metadata.host(snapshot), expected)
    last = cache._req_last_location(req)
    assert last.dtype == torch.int64
    assert last.tolist() == ([-1] if not prefix_length else [int(slots[prefix_length - 1])])
    if not prefix_length:
        assert cache._req_last_location(req) is last
    rows.write((0, slice(0, 4)), torch.zeros(4, dtype=torch.int64))
    assert torch.equal(metadata.host(snapshot), expected)
    assert last.tolist() == ([-1] if not prefix_length else [int(slots[prefix_length - 1])])
    allocator.free(slots)
    assert allocator.available_size() == 32


@pytest.mark.parametrize("entry", ["release_aborted_request", "finish"])
def test_hybrid_abort_retains_store_source_until_transfer_completion(entry):
    cache, req, _, _ = _make_layerwise_restore()
    handle = req.cache_request_handle
    store_key = _tracking_key(req.rid) + ":flexkv-store:0"
    node, dec_params = object(), object()
    cache._inflight_store_nodes[store_key] = (node, dec_params)

    if entry == "finish":
        cache.finish(handle, CacheRequestOutcome.ABORT)
    else:
        cache.release_aborted_request(handle)

    # A launched D2H still reads the source slots: abort must not unlock them.
    cache._inner_cache.dec_lock_ref.assert_not_called()
    assert cache._inflight_store_nodes[store_key] == (node, dec_params)
    cache.flexkv_connector.check_completed_stores.return_value = [store_key]
    cache._drain_completed_stores()
    cache._inner_cache.dec_lock_ref.assert_called_once_with(node, dec_params)
    assert store_key not in cache._inflight_store_nodes


def test_stale_hybrid_abort_does_not_cancel_a_new_request_attempt():
    cache, previous, params, _ = _make_layerwise_restore()
    cache.init_load_back(params)
    cache.release_aborted_request(previous.cache_request_handle)
    current = SimpleNamespace(**vars(previous))
    current.kv = dataclasses.replace(previous.kv)
    current.cache_request_handle = CacheRequestHandle(previous.rid, 1)
    cache._load_markers[_tracking_key(previous.rid, 1)] = SimpleNamespace(
        device_length=0
    )
    cache._alloc_restore_slots.return_value = torch.arange(40, 44, dtype=torch.int64)
    cache.init_load_back(
        InitLoadBackParams(
            best_match_node=current.last_node, host_hit_length=4, req=current
        )
    )

    # A late abort for the retired attempt must not touch the retry's lease.
    cache.release_aborted_request(previous.cache_request_handle)

    assert cache.has_uncommitted_restore(current)
    assert cache._restore_leases[_tracking_key(previous.rid, 1)].req is current
    cache.flexkv_connector.cancel_prefetch.assert_called_with(
        _tracking_key(previous.rid, 0)
    )
    cache.token_to_kv_pool_allocator.free.assert_not_called()


def test_restored_swa_less_prefix_is_evicted_before_any_checkpoint():
    """A restore marks its SWA-less prefix evicted immediately.

    ``alloc_extend_swa_tail`` maps SWA only for the trailing page, so a
    release that never checkpoints (abort of a chunked prefill) must not free
    the unmapped SWA peers of the rest: that pushes the padding slot into the
    SWA free list once per restored page and overflows its available size.
    """
    cache, req, _, _ = _make_layerwise_restore()
    cache.supports_swa = lambda: True
    restored = torch.arange(20, 28, dtype=torch.int64)
    cache._alloc_restore_slots = MagicMock(return_value=restored)
    cache.flexkv_connector.start_load_kv_layerwise.return_value = (restored.numel(), 0)

    loaded, _ = cache.init_load_back(
        InitLoadBackParams(
            best_match_node=req.last_node, host_hit_length=restored.numel(), req=req
        )
    )

    assert loaded == restored.numel()
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == restored.numel() - 4
    assert not hasattr(req, "_flexkv_swa_evicted_seqlen")


@pytest.mark.parametrize("loaded", [2, 5])
def test_unexpected_layerwise_length_retains_every_slot_until_drained_reset(loaded):
    cache, req, params, restored = _make_layerwise_restore(loaded)
    with pytest.raises(RuntimeError, match="Unexpected layerwise restore length"):
        cache.init_load_back(params)
    cache.token_to_kv_pool_allocator.free.assert_not_called()
    assert req.pending_restore_slots is restored
    assert cache.has_uncommitted_restore(req)
    order = []
    cache.flexkv_connector.reset.side_effect = lambda: order.append("drain")
    cache.token_to_kv_pool_allocator.free.side_effect = lambda _s: order.append("free")
    cache._inner_cache.reset.side_effect = lambda: order.append("tree")
    cache.reset()
    assert order == ["drain", "free", "tree"]
    cache.token_to_kv_pool_allocator.free.assert_called_once_with(restored)
    assert not cache.has_uncommitted_restore(req)


def test_zero_layerwise_return_releases_prelaunch_allocation():
    cache, req, params, restored = _make_layerwise_restore(0)
    loaded, _ = cache.init_load_back(params)
    assert loaded == 0
    cache.token_to_kv_pool_allocator.free.assert_called_once_with(restored)
    assert not cache.has_uncommitted_restore(req)


@pytest.mark.parametrize("method", ["checkpoint", "checkpoint"])
@pytest.mark.parametrize("mismatch", ["identity", "generation", "slots"])
def test_hybrid_lease_mismatch_fails_before_inner_cache_mutation(method, mismatch):
    cache, req, params, restored = _make_layerwise_restore()
    cache.init_load_back(params)
    lease = cache._restore_leases[_tracking_key(req.rid)]
    if mismatch == "identity":
        req = SimpleNamespace(**vars(req))
    elif mismatch == "generation":
        req.pending_restore_generation += 1
    else:
        req.pending_restore_slots = req.pending_restore_slots.clone()
    req._flexkv_swa_evicted_seqlen = 8

    with pytest.raises(RuntimeError, match="restore lease mismatch"):
        if method == "checkpoint":
            cache.checkpoint(req, up_to=0)  # was is_insert=False
        else:
            cache.checkpoint(req, chunked=True)
    getattr(cache._inner_cache, method).assert_not_called()
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 0
    cache.token_to_kv_pool_allocator.free.assert_not_called()
    assert cache.has_uncommitted_restore(req)
    assert cache._restore_leases[_tracking_key(req.rid)] is lease
    cache.reset()
    cache.token_to_kv_pool_allocator.free.assert_called_once_with(restored)
    assert cache._restore_leases == {}


def test_hybrid_abort_unblocks_rid_but_keeps_slots_until_cleanup():
    cache, req, params, restored = _make_layerwise_restore()
    cache.init_load_back(params)
    cache.release_aborted_request(req.cache_request_handle)

    assert not cache.has_uncommitted_restore(req)
    assert req._flexkv_uncached_restore is True
    assert cache._aborted_restore_leases[req.pending_restore_generation].req is req
    assert req.pending_restore_slots is restored
    # Abort notification is not completion of the asynchronous H2D writer.
    cache.token_to_kv_pool_allocator.free.assert_not_called()

    # The real completion path still runs cleanly afterwards.
    cache.checkpoint(req, up_to=4)  # was is_insert=False; ensure req.finished() is False in test setup
    cache._inner_cache.checkpoint.assert_called_once()
    assert not cache.has_uncommitted_restore(req)
    assert cache._aborted_restore_leases == {}
    cache.token_to_kv_pool_allocator.free.assert_not_called()

    # And the aborted rid stays schedulable: a requeued restore is accepted.
    cache._load_markers[_tracking_key(req.rid)] = SimpleNamespace(device_length=0)
    cache.init_load_back(params)
    assert cache.has_uncommitted_restore(req)
    assert req.pending_restore_slots is restored


def test_hybrid_old_abort_cleanup_preserves_reused_rid_with_real_inner_cache():
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

    cache, old, params, old_slots = _make_layerwise_restore()
    allocator = cache.token_to_kv_pool_allocator
    inner = RadixCache.create_simulated(mock_allocator=allocator, page_size=4)
    cache._inner_cache = inner
    old.last_node = inner.root_node
    old.kv.req_pool_idx = 0
    old.extra_key = None
    old.cache_salt = None
    cache.init_load_back(params)
    cache.release_aborted_request(old.cache_request_handle)
    new = copy.copy(old)
    new.kv = dataclasses.replace(old.kv)
    new.kv.req_pool_idx = 1
    new_slots = torch.arange(40, 44, dtype=torch.int64)
    cache._alloc_restore_slots.return_value = new_slots
    cache._load_markers[_tracking_key(new.rid)] = SimpleNamespace(device_length=0)
    cache.init_load_back(
        InitLoadBackParams(best_match_node=new.last_node, host_hit_length=4, req=new)
    )
    live = set(old_slots.tolist() + new_slots.tolist())

    def free(slots):
        for slot in slots.tolist():
            assert slot in live, f"double free: {slot}"
            live.remove(slot)

    allocator.free.side_effect = free
    allocator.free_segment.side_effect = lambda slots, **kw: free(slots)
    allocator.free_segments.side_effect = lambda spans: [
        free(slots) for slots, _ in spans
    ]
    allocator.free_full_segments.side_effect = allocator.free_segments.side_effect
    inner.req_to_token_pool = ReqToTokenPool(
        size=2, max_context_len=4, device="cpu", enable_memory_saver=False
    )
    inner.req_to_token_pool.write((0, slice(0, 4)), old_slots)
    cache.checkpoint(old, up_to=4)
    assert live == set(old_slots.tolist() + new_slots.tolist())
    assert cache._restore_leases[_tracking_key(new.rid)].req is new
    assert cache._aborted_restore_leases == {}
    inner.req_to_token_pool.write((1, slice(0, 4)), new_slots)
    cache.checkpoint(new, up_to=4)
    assert live == set(old_slots.tolist())
    inner.unlock(old.lock)
    inner.unlock(new.lock)
    inner.evict(EvictParams(num_tokens=4))
    cache.reset()
    assert not live


@pytest.mark.parametrize("stale", ["generation", "slots"])
def test_hybrid_reset_reclaims_orphaned_abort_despite_stale_request_fields(stale):
    cache, req, params, restored = _make_layerwise_restore()
    cache.init_load_back(params)
    cache.release_aborted_request(req.cache_request_handle)
    if stale == "generation":
        req.pending_restore_generation += 100
    else:
        req.pending_restore_slots = req.pending_restore_slots.clone()
    cache.reset()
    cache.token_to_kv_pool_allocator.free.assert_called_once_with(restored)
    assert cache._aborted_restore_leases == {}


@pytest.mark.parametrize("failure", [False, True])
def test_hybrid_reset_fences_connector_before_reclaiming_slots(failure):
    cache, req, params, _ = _make_layerwise_restore()
    cache.init_load_back(params)
    order = []

    def drain():
        order.append("connector")
        if failure:
            raise RuntimeError("transfer still active")

    cache.flexkv_connector.reset.side_effect = drain
    cache.token_to_kv_pool_allocator.free.side_effect = lambda _s: order.append("free")
    cache._inner_cache.reset.side_effect = lambda: order.append("tree")
    if not failure:
        cache.reset()
        assert order == ["connector", "free", "tree"]
        assert not cache.has_uncommitted_restore(req)
    else:
        with pytest.raises(RuntimeError, match="transfer still active"):
            cache.reset()
        assert order == ["connector"]
        assert cache.has_uncommitted_restore(req)
        cache.token_to_kv_pool_allocator.free.assert_not_called()
        cache._inner_cache.reset.assert_not_called()


def _make_unaligned_draft_swa_restore(backend):
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=256))
    rows = ReqToTokenPool(4, 2048, "cpu", enable_memory_saver=False)
    pool = SWAKVPool(
        size=2048,
        size_swa=2048,
        page_size=256,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=8,
        swa_attention_layer_ids=[0],
        full_attention_layer_ids=[1],
        device="cpu",
    )
    allocator = SWATokenToKVPoolAllocator(
        size=2048,
        size_swa=2048,
        page_size=256,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=False,
        req_to_token_pool=rows,
    )
    inner = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=rows,
            token_to_kv_pool_allocator=allocator,
            page_size=256,
            sliding_window_size=128,
            tree_components=(ComponentType.FULL, ComponentType.SWA),
            tree_core_backend=backend,
        )
    )
    cache, _, _, _ = _make_layerwise_restore(loaded=768)
    cache._inner_cache = inner
    cache.req_to_token_pool = rows
    cache.token_to_kv_pool_allocator = allocator
    cache.page_size = 256
    cache.supports_swa = inner.supports_swa
    cache._rebuild_draft_swa = True
    cache._swa_grid_tokens = 256
    cache._store_prefix = MagicMock()
    req = Req("request", "", array("q", range(1280)), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    req.last_node = inner.root_node_handle()
    req.lock = inner.lock(req.last_node)
    (req.kv.req_pool_idx,) = rows.alloc([req])
    restored = allocator.full_attn_allocator.alloc(768)
    swa = allocator.swa_attn_allocator.alloc(256)
    allocator.set_full_to_swa_mapping(restored[-256:], swa)
    cache._alloc_restore_slots.return_value = restored
    loaded, _ = cache.init_load_back(
        InitLoadBackParams(best_match_node=req.last_node, host_hit_length=768, req=req)
    )
    assert loaded == 768
    assert req.swa_branching_seqlen is None
    req.prefix_len = loaded
    extension = allocator.full_attn_allocator.alloc(256)
    swa = allocator.swa_attn_allocator.alloc(256)
    allocator.set_full_to_swa_mapping(extension, swa)
    full = torch.cat((restored, extension))
    rows.write((req.kv.req_pool_idx, slice(0, 1024)), full)
    req.extend_end = req.kv.kv_committed_len = req.kv.kv_allocated_len = 1012
    return cache, req, full


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("draft_gate", [False, True])
def test_unaligned_draft_swa_restore_defers_insert_and_keeps_request_ownership(
    backend, abort, draft_gate
):
    from sglang.srt.mem_cache.common import checkpoint_kv_cache, release_kv_cache

    cache, req, full = _make_unaligned_draft_swa_restore(backend)
    inner, allocator = cache._inner_cache, cache.token_to_kv_pool_allocator
    initial_lock = req.lock
    assert req.extend_end - req.prefix_len == 244
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 512
    assert cache.has_uncommitted_restore(req)
    assert allocator.full_available_size() == 1024
    cache._rebuild_draft_swa = draft_gate
    with (
        patch.object(inner, "insert", wraps=inner.insert) as insert,
        patch.object(inner, "checkpoint", wraps=inner.checkpoint) as checkpoint,
        patch.object(
            inner, "advance_unpublished_req", wraps=inner.advance_unpublished_req
        ) as advance,
    ):
        checkpoint_kv_cache(req, cache)
        insert.assert_not_called()
        if draft_gate:
            advance.assert_called_once_with(req)
            checkpoint.assert_not_called()
        else:
            advance.assert_not_called()
            checkpoint.assert_called_once_with(req, up_to=1012)
    assert req.prefix_len == 1012
    assert req.kv.cache_protected_len == 0
    assert inner.is_root(req.last_node)
    if draft_gate:
        assert req.lock is initial_lock
    assert req.swa_branching_seqlen is None
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 768
    assert not cache.has_uncommitted_restore(req)
    assert not cache._restore_leases
    assert not cache._aborted_restore_leases
    assert req.pending_restore_slots is None
    assert req.pending_restore_generation is None
    assert req._flexkv_uncached_restore is False
    assert torch.equal(cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :1024], full)
    assert bool((allocator.translate_loc_from_full_to_swa(full[:768]) == 0).all())
    assert bool((allocator.translate_loc_from_full_to_swa(full[768:]) > 0).all())
    assert allocator.full_available_size() == 1024
    assert allocator.swa_available_size() == 1792
    assert inner.full_evictable_size() + inner.full_protected_size() == 0
    cache._store_prefix.assert_not_called()
    cache.evict(EvictParams(num_tokens=2048, swa_num_tokens=2048))
    assert allocator.full_available_size() == 1024
    assert allocator.swa_available_size() == 1792

    if not abort:
        req.extend_end = req.kv.kv_committed_len = req.kv.kv_allocated_len = 1024
        checkpoint_kv_cache(req, cache)
        assert req.kv.cache_protected_len == 1024
        assert req.lock is not initial_lock
        assert torch.equal(inner.path_device_indices(req.last_node), full)
        assert allocator.full_available_size() == 1024
        assert allocator.swa_available_size() == 1792
        assert cache._store_prefix.called
    cache.release_aborted_request(req.cache_request_handle)
    release_kv_cache(req, cache, checkpoint=False)
    assert req.kv.is_kv_released
    assert req.lock is None
    cache.evict(EvictParams(num_tokens=2048, swa_num_tokens=2048))
    assert allocator.full_available_size() == 2048
    assert allocator.swa_available_size() == 2048
    cache.release_aborted_request(req.cache_request_handle)
    cache.reset()
    assert allocator.full_available_size() == 2048
    assert allocator.swa_available_size() == 2048


def _make_expired_draft_swa_branch(backend, *, frontier=8, enabled=True):
    helpers = _load_sibling_test_module("test_rust_tree_core_integration")
    _key, _swa_cache = helpers._key, helpers._swa_cache

    inner, allocator = _swa_cache(window=4, page_size=4, backend=backend)

    def allocate_pages(length):
        full = allocator.full_attn_allocator.alloc(length)
        swa = allocator.swa_attn_allocator.alloc(length)
        allocator.set_full_to_swa_mapping(full, swa)
        return full

    old = allocate_pages(8)
    inner.insert(InsertParams(key=_key(range(4)), value=old[:4]))
    allocator.free_swa(old[4:])
    inner.insert(
        InsertParams(
            key=_key(range(8)),
            value=old,
            prev_prefix_len=4,
            component_evicted_seqlens={ComponentType.SWA: 8},
        )
    )
    req = Req("stale-branch", "", array("q", range(12)), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    matched = inner.match_prefix(MatchPrefixParams(key=_key(range(12)), req=req))
    assert matched.device_prefix_len == 4
    assert matched.swa_branching_seqlen == 8
    req.prefix_len = req.kv.cache_protected_len = 4
    req.last_node = matched.last_device_node
    req.lock = inner.lock(req.last_node)
    req.swa_branching_seqlen = matched.swa_branching_seqlen
    req.extend_end = req.kv.kv_committed_len = req.kv.kv_allocated_len = 12
    req.kv.req_pool_idx = 0
    private = allocate_pages(8)
    allocator.free_swa(private[: frontier - 4])
    req.kv.set_evicted_seqlen(ComponentType.SWA, frontier)
    inner.req_to_token_pool.write((0, slice(0, 12)), torch.cat((old[:4], private)))

    cache, _, _, _ = _make_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache.token_to_kv_pool_allocator = allocator
    cache.supports_swa = inner.supports_swa
    cache._load_markers.clear()
    cache._swa_grid_tokens = 0
    cache._rebuild_draft_swa = enabled
    return cache, req, old, private


def _release_expired_draft_swa_branch(cache, req, private):
    allocator = cache.token_to_kv_pool_allocator
    allocator.free(private)
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert allocator.full_available_size() == 64
    assert allocator.swa_available_size() == 64


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("enabled", [False, True])
def test_expired_draft_swa_branch_checkpoint_uses_current_endpoint(backend, enabled):
    cache, req, old, private = _make_expired_draft_swa_branch(backend, enabled=enabled)
    inner, allocator = cache._inner_cache, cache.token_to_kv_pool_allocator
    initial_lock = req.lock
    row = inner.req_to_token_pool.req_to_token[0, :12].clone()
    assert allocator.full_available_size() == 48
    assert allocator.swa_available_size() == 56

    if not enabled:
        with patch.object(inner, "insert", wraps=inner.insert) as insert:
            cache.checkpoint(req, up_to=12)
            insert.assert_not_called()
        assert req.swa_branching_seqlen == 8
        assert req.kv.cache_protected_len == 4
        assert torch.equal(inner.path_device_indices(req.last_node), old[:4])
        assert torch.equal(inner.req_to_token_pool.req_to_token[0, :12], row)
        assert allocator.full_available_size() == 48
        _release_expired_draft_swa_branch(cache, req, private)
        return

    cache.checkpoint(req, up_to=12)
    assert req.swa_branching_seqlen is None
    assert req.kv.cache_protected_len == 12
    assert req.lock is not initial_lock
    canonical = torch.cat((old, private[4:]))
    assert torch.equal(inner.path_device_indices(req.last_node), canonical)
    assert torch.equal(inner.req_to_token_pool.req_to_token[0, :12], canonical)
    mapping = allocator.translate_loc_from_full_to_swa(canonical)
    assert bool((mapping[:4] > 0).all())
    assert bool((mapping[4:8] == 0).all())
    assert bool((mapping[8:] > 0).all())
    assert allocator.full_available_size() == 52
    assert allocator.swa_available_size() == 56
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert allocator.full_available_size() == 52
    assert allocator.swa_available_size() == 60
    assert bool((allocator.translate_loc_from_full_to_swa(canonical[-4:]) > 0).all())
    _release_expired_draft_swa_branch(cache, req, private[:0])


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_protected_draft_swa_branch_does_not_limit_current_checkpoint(backend):
    cache, req, old, private = _make_expired_draft_swa_branch(backend)
    inner, allocator = cache._inner_cache, cache.token_to_kv_pool_allocator
    req.swa_branching_seqlen = 4
    initial_lock = req.lock
    assert req.kv.cache_protected_len == 4
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 8
    cache.checkpoint(req, up_to=12)
    assert req.swa_branching_seqlen == 4
    assert req.kv.cache_protected_len == 12
    assert req.lock is not initial_lock
    canonical = torch.cat((old, private[4:]))
    assert torch.equal(inner.path_device_indices(req.last_node), canonical)
    assert torch.equal(inner.req_to_token_pool.req_to_token[0, :12], canonical)
    assert bool((allocator.translate_loc_from_full_to_swa(canonical[-4:]) > 0).all())
    assert allocator.full_available_size() == 52
    assert allocator.swa_available_size() == 56
    _release_expired_draft_swa_branch(cache, req, private[:0])


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize(
    "enabled,branch,frontier", [(False, 8, 8), (True, 4, 8), (True, 8, 4), (True, 16, 8)]
)
def test_expired_draft_swa_branch_keeps_disabled_protected_live_or_future_branch(
    backend, enabled, branch, frontier
):
    cache, req, _, private = _make_expired_draft_swa_branch(
        backend, frontier=frontier, enabled=enabled
    )
    req.swa_branching_seqlen = branch
    initial_lock = req.lock
    row = cache.req_to_token_pool.req_to_token[0, :12].clone()
    cache._retire_expired_draft_swa_branch(req, up_to=12)
    assert req.swa_branching_seqlen == branch
    assert req.kv.cache_protected_len == 4
    assert req.lock is initial_lock
    assert torch.equal(cache.req_to_token_pool.req_to_token[0, :12], row)
    _release_expired_draft_swa_branch(cache, req, private)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("up_to,frontier", [(8, 8), (11, 8), (12, 12)])
def test_expired_draft_swa_branch_defers_incomplete_current_tail_before_insert(
    backend, up_to, frontier
):
    cache, req, _, private = _make_expired_draft_swa_branch(backend, frontier=frontier)
    allocator = cache.token_to_kv_pool_allocator
    initial_lock = req.lock
    row = cache.req_to_token_pool.req_to_token[0, :12].clone()
    available = (allocator.full_available_size(), allocator.swa_available_size())
    with patch.object(cache._inner_cache, "insert", wraps=cache._inner_cache.insert) as insert:
        cache.checkpoint(req, up_to=up_to)
        insert.assert_not_called()
    assert req.swa_branching_seqlen == 8
    assert req.kv.cache_protected_len == 4
    assert req.lock is initial_lock
    assert torch.equal(cache.req_to_token_pool.req_to_token[0, :12], row)
    assert (allocator.full_available_size(), allocator.swa_available_size()) == available
    _release_expired_draft_swa_branch(cache, req, private)


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("layerwise", [False, True])
@pytest.mark.parametrize("branch", [4, 12, 16, None])
def test_swa_restore_checkpoint_reuses_full_only_branch(backend, layerwise, branch):
    helpers = _load_sibling_test_module("test_rust_tree_core_integration")
    _key, _swa_cache = helpers._key, helpers._swa_cache

    inner, allocator = _swa_cache(window=4, page_size=4, backend=backend)

    def allocate_pages(length):
        # Exercise real paged allocation and mappings without GPU-only extend.
        full = allocator.full_attn_allocator.alloc(length)
        swa = allocator.swa_attn_allocator.alloc(length)
        allocator.set_full_to_swa_mapping(full, swa)
        return full

    old = allocate_pages(4)
    allocator.free_swa(old)
    inner.insert(
        InsertParams(
            key=_key(range(4)),
            value=old,
            component_evicted_seqlens={ComponentType.SWA: 4},
        )
    )
    req = Req("request", "", array("q", range(16)), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    req.extend_end = 12
    req.kv.req_pool_idx = 0
    matched = inner.match_prefix(MatchPrefixParams(key=_key(range(12)), req=req))
    assert matched.device_prefix_len == 0
    assert matched.swa_branching_seqlen == 4
    req.prefix_len = matched.device_prefix_len
    req.last_node = matched.last_device_node
    req.swa_branching_seqlen = branch

    cache, _, _, _ = _make_layerwise_restore(loaded=12)
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache.token_to_kv_pool_allocator = allocator
    cache.supports_swa = inner.supports_swa
    cache.flexkv_connector.enable_layerwise = layerwise
    cache.flexkv_connector.retrieve_kv.return_value = 12
    restored = allocate_pages(12)
    allocator.free_swa(restored[:-4])
    cache._alloc_restore_slots.return_value = restored

    loaded, _ = cache.init_load_back(
        InitLoadBackParams(best_match_node=req.last_node, host_hit_length=12, req=req)
    )
    assert loaded == 12
    assert req.swa_branching_seqlen == (16 if branch == 16 else None)
    req.prefix_len += loaded
    req.kv.kv_committed_len = loaded
    inner.req_to_token_pool.write((0, slice(0, loaded)), restored)
    cache.checkpoint(req, up_to=12)

    assert req.kv.cache_protected_len == 12
    assert inner.path_device_indices(req.last_node).numel() == 12
    assert inner.req_to_token_pool.req_to_token[0, :12].tolist() == (
        old.tolist() + restored[4:].tolist()
    )
    # Deduplicate the restored FULL overlap without losing or double-freeing SWA.
    assert allocator.full_available_size() == 52
    assert allocator.swa_available_size() == 60
    assert not cache.has_uncommitted_restore(req)


@pytest.mark.parametrize(
    "failure",
    [
        "lookup-miss",
        "allocation",
        "sync-zero",
        "sync-partial",
        "layerwise-zero",
        "layerwise-partial",
        "layerwise-excess",
        "connector-error",
    ],
)
def test_failed_restore_preserves_swa_repair_boundary(failure):
    cache, req, params, _ = _make_layerwise_restore()
    cache.supports_swa = lambda: True
    req.swa_branching_seqlen = 4
    expected_error = None
    if failure == "lookup-miss":
        params.host_hit_length = 0
    elif failure == "allocation":
        cache._alloc_restore_slots.return_value = None
    elif failure.startswith("sync-"):
        cache.flexkv_connector.enable_layerwise = False
        cache.flexkv_connector.retrieve_kv.return_value = (
            0 if failure == "sync-zero" else 2
        )
    elif failure == "connector-error":
        cache.flexkv_connector.start_load_kv_layerwise.side_effect = RuntimeError(
            "transfer failed"
        )
        expected_error = "transfer failed"
    else:
        loaded = {"layerwise-zero": 0, "layerwise-partial": 2, "layerwise-excess": 5}
        cache.flexkv_connector.start_load_kv_layerwise.return_value = (
            loaded[failure],
            0,
        )
        if failure != "layerwise-zero":
            expected_error = "Unexpected layerwise restore length"
    if expected_error:
        with pytest.raises(RuntimeError, match=expected_error):
            cache.init_load_back(params)
    else:
        loaded, _ = cache.init_load_back(params)
        assert loaded == 0
    assert req.swa_branching_seqlen == 4


def test_swa_restore_repair_boundary_includes_existing_device_prefix():
    cache, req, params, _ = _make_layerwise_restore()
    cache.supports_swa = lambda: True
    req.prefix_len = 8
    cache._load_markers[_tracking_key(req.rid)].device_length = 8
    req.swa_branching_seqlen = 12
    loaded, _ = cache.init_load_back(params)
    assert loaded == 4
    assert req.swa_branching_seqlen is None


class _StoreReadyEvent:
    def __init__(self):
        self.ready = False
        self.fenced = False

    def query(self):
        return self.ready

    def synchronize(self):
        self.fenced = True
        self.ready = True

    def record(self, stream):
        stream.operations.append(lambda: setattr(self, "ready", True))


class _StoreCopyStream:
    """Execute D2H operations only after their modeled CUDA event dependency."""

    def __init__(self, fail_after_copy=False):
        self.operations = []
        self.enqueued_copies = 0
        self.completed_copies = 0
        self.fail_after_copy = fail_after_copy

    def wait_event(self, event):
        self.operations.append(event)

    def enqueue_copy(self, destination, source, *, non_blocking):
        assert non_blocking
        self.enqueued_copies += 1

        def complete():
            destination.copy_(source)
            self.completed_copies += 1

        self.operations.append(complete)
        if self.fail_after_copy:
            raise RuntimeError("mapping copy enqueue failed")
        return destination

    def advance(self):
        while self.operations:
            operation = self.operations[0]
            if isinstance(operation, _StoreReadyEvent):
                if not operation.query():
                    return
            else:
                operation()
            self.operations.pop(0)

    def synchronize(self):
        for operation in self.operations:
            if isinstance(operation, _StoreReadyEvent) and not operation.query():
                operation.synchronize()
        self.advance()


def _defer_mapping_copies(cache, *, fail_after_copy=False):
    """Exercise the real CUDA staging path with CPU-backed snapshot buffers."""
    producer = _StoreReadyEvent()
    stream = _StoreCopyStream(fail_after_copy)
    cache.store_stream = stream
    stage = cache._stage_store_copy
    empty = torch.empty

    def allocate(shape, *, dtype, pin_memory):
        assert pin_memory
        return empty(shape, dtype=dtype).fill_(-1)

    def enqueue(destination, source, *, non_blocking):
        return stream.enqueue_copy(destination, source, non_blocking=non_blocking)

    def stage_cuda(pending):
        # The real allocator is CPU-backed; model its GPU producer event while
        # leaving the production wait/copy/ready-event path unchanged.
        pending.producer_event = producer
        with (
            patch("torch.cuda.stream", return_value=nullcontext()),
            patch("torch.cuda.Event", _StoreReadyEvent),
            patch("torch.empty", side_effect=allocate),
            patch.object(torch.Tensor, "copy_", enqueue),
        ):
            stage(pending)

    cache._stage_store_copy = stage_cuda
    return producer, stream


class _DeferredStoreConnector:
    """Controlled admission/transfer completion with real radix and allocators."""

    supports_cache_namespace = True

    def __init__(self):
        self._swa_kv_pool = object()
        self.cache_config = SimpleNamespace(swa=object(), enable_swa_transfer=True)
        self.batches = []
        self.completed = []
        self.ready_limit = None
        self.reset_count = 0
        self.admission_ready = True
        self.admission_task_ids = None
        self.pending_admission = None
        self.pending_stores = None
        self.admitted = []
        self.polls = []
        self.ready_polls = []

    def sync_ready_store_rids(self, rids, *, require_all_ranks=False):
        assert require_all_ranks
        self.ready_polls.append(list(rids))
        return rids[: self.ready_limit]

    def submit_store_kv_batch(self, stores):
        assert self.pending_admission is None
        for store in stores:
            if store.get("validation_error"):
                raise ValueError(store["validation_error"])
        self.batches.append(stores)
        self.pending_admission = object()
        self.pending_stores = stores
        return self.pending_admission

    def poll_store_kv_batch(self, handle):
        assert handle is self.pending_admission
        self.polls.append(handle)
        if not self.admission_ready:
            return None
        self.admitted.append(self.pending_stores)
        task_ids = (
            list(range(len(self.pending_stores)))
            if self.admission_task_ids is None
            else self.admission_task_ids
        )
        self.pending_admission = None
        self.pending_stores = None
        return task_ids

    def check_completed_stores(self):
        completed, self.completed = self.completed, []
        return completed

    def drain_launched_loads(self):
        pass

    def release_pending(self, rid):
        pass

    def cancel_prefetch(self, rid):
        pass

    def reset(self):
        self.reset_count += 1
        self.pending_admission = None
        self.pending_stores = None
        self.completed.clear()


def _make_real_storing_swa_cache(backend):
    _swa_cache = _load_sibling_test_module("test_rust_tree_core_integration")._swa_cache

    inner, allocator = _swa_cache(window=4, page_size=4, backend=backend)
    cache, _, _, _ = _make_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache.token_to_kv_pool_allocator = allocator
    cache.supports_swa = inner.supports_swa
    cache._load_markers.clear()
    cache.flexkv_connector = _DeferredStoreConnector()
    cache._swa_grid_tokens = 4
    req = Req("store", "", array("q", range(12)), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    req.kv.req_pool_idx = 0
    req.last_node = inner.root_node_handle()

    def checkpoint(end):
        start = req.kv.cache_protected_len
        full = allocator.full_attn_allocator.alloc(end - start)
        swa = allocator.swa_attn_allocator.alloc(end - start)
        allocator.set_full_to_swa_mapping(full, swa)
        inner.req_to_token_pool.write((0, slice(start, end)), full)
        req.extend_end = end
        req.kv.kv_committed_len = end
        cache.checkpoint(req, up_to=end)
        return full, swa

    return cache, req, checkpoint


def test_early_mapping_copy_waits_for_producer_and_is_never_restaged():
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    producer, stream = _defer_mapping_copies(cache)
    full, swa = checkpoint(4)
    pending = next(iter(cache._pending_store_copies.values()))
    full_snapshot, swa_snapshot = pending.cpu_indices, pending.cpu_swa_indices
    assert stream.enqueued_copies == 2
    assert not cache.flexkv_connector.ready_polls
    assert not cache.flexkv_connector.batches
    assert not cache.flexkv_connector.polls
    assert not cache._pending_store_launches

    # D2H was enqueued at checkpoint, but cannot consume producer-owned data.
    stream.advance()
    assert stream.completed_copies == 0
    assert bool((full_snapshot == -1).all())
    assert bool((swa_snapshot == -1).all())
    cache.check_hicache_events()
    producer.synchronize()
    cache.check_hicache_events()
    assert cache.flexkv_connector.ready_polls == [[], []]
    assert not cache.flexkv_connector.batches
    assert stream.enqueued_copies == 2
    assert not pending.ready_event.query()

    stream.advance()
    assert stream.completed_copies == 2
    assert pending.ready_event.query()
    assert torch.equal(full_snapshot, full)
    assert torch.equal(swa_snapshot, swa)
    for _ in range(3):
        cache.check_hicache_events()
    assert len(cache.flexkv_connector.batches) == 1
    batch = cache.flexkv_connector.batches[0][0]
    assert batch["kv_indices"] is full_snapshot
    assert batch["swa_indices"] is swa_snapshot
    assert stream.enqueued_copies == stream.completed_copies == 2
    assert cache._inflight_store_requests[pending.store_key] is pending
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.flexkv_connector.completed = [pending.store_key]
    cache.check_hicache_events()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


@pytest.mark.parametrize("hook", ["reset", "release_host_resources"])
@pytest.mark.parametrize("failed_fence", ["producer", "copy", "connector"])
def test_partial_copy_failure_retains_sources_until_successful_reset(hook, failed_fence):
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    producer, stream = _defer_mapping_copies(cache, fail_after_copy=True)
    with pytest.raises(RuntimeError, match="mapping copy enqueue failed"):
        checkpoint(4)
    pending = next(iter(cache._pending_store_launches.values()))
    full, swa, destination = (
        pending.kv_indices,
        pending.swa_indices,
        pending.cpu_indices,
    )
    assert stream.enqueued_copies == 1
    assert stream.completed_copies == 0
    assert destination is not None
    assert pending.cpu_swa_indices is None
    assert pending.ready_event is None
    assert not cache._pending_store_copies
    assert cache._store_submission_failed
    assert not cache.flexkv_connector.ready_polls
    assert not cache.flexkv_connector.batches
    assert not cache.flexkv_connector.polls

    cache.release_aborted_request(req.cache_request_handle)
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 60
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 60
    with pytest.raises(RuntimeError, match="reset is required"):
        cache.check_hicache_events()
    assert stream.enqueued_copies == 1

    order = []
    synchronize_producer = producer.synchronize
    synchronize_copy = stream.synchronize
    reset_connector = cache.flexkv_connector.reset
    release_lock = cache._inner_cache.dec_lock_ref

    def fence_producer():
        order.append("producer")
        synchronize_producer()

    def fence_copy():
        assert producer.fenced
        order.append("copy")
        synchronize_copy()

    def drain():
        assert producer.fenced
        assert stream.completed_copies == 1
        assert cache._pending_store_launches[pending.store_key] is pending
        assert not cache._host_transfer_moves_allowed()
        order.append("connector")
        reset_connector()

    def release(node, params):
        assert order[-1] == "connector"
        assert torch.equal(destination, full)
        order.append("unlock")
        return release_lock(node, params)

    producer.synchronize = fence_producer
    stream.synchronize = fence_copy
    cache.flexkv_connector.reset = drain
    cache.token_to_kv_pool_host = SimpleNamespace(destroy=lambda: None)
    target, method = {
        "producer": (producer, "synchronize"),
        "copy": (stream, "synchronize"),
        "connector": (cache.flexkv_connector, "reset"),
    }[failed_fence]
    with (
        patch.object(target, method, side_effect=RuntimeError("reset fence failed")),
        patch.object(cache._inner_cache, "dec_lock_ref", side_effect=release) as unlock,
    ):
        with pytest.raises(RuntimeError, match="reset fence failed"):
            getattr(cache, hook)()
        unlock.assert_not_called()
    assert cache._pending_store_launches[pending.store_key] is pending
    assert pending.kv_indices is full
    assert pending.swa_indices is swa
    assert pending.cpu_indices is destination
    assert pending.store_key in cache._inflight_store_nodes
    assert cache._store_submission_failed
    assert not cache._host_transfer_moves_allowed()
    assert cache.token_to_kv_pool_allocator.full_available_size() == 60
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 60
    assert cache.flexkv_connector.reset_count == 0

    order.clear()
    with patch.object(cache._inner_cache, "dec_lock_ref", side_effect=release):
        getattr(cache, hook)()
    assert order == ["producer", "copy", "connector", "unlock"]
    assert stream.enqueued_copies == stream.completed_copies == 1
    assert not cache._pending_store_launches
    assert not cache._pending_store_copies
    assert not cache._inflight_store_nodes
    assert not cache._store_submission_failed
    assert cache.flexkv_connector.reset_count == 1
    if hook == "reset":
        cache.token_to_kv_pool_allocator.clear()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_store_grid_keeps_each_chunk_swa_until_actual_batch_completion(backend):
    cache, req, checkpoint = _make_real_storing_swa_cache(backend)
    full0, swa0 = checkpoint(4)
    full1, swa1 = checkpoint(8)
    pending = list(cache._pending_store_copies.values())
    assert [list(p.token_ids) for p in pending] == [list(range(4)), list(range(8))]
    assert torch.equal(pending[0].kv_indices, full0)
    assert torch.equal(pending[0].swa_indices, swa0)
    assert torch.equal(pending[1].swa_indices[-4:], swa1)
    assert not cache._host_transfer_moves_allowed()

    # Release the request's own receipt, then try both eviction paths. Only the
    # two independent store receipts keep the first chunk's SWA alive now.
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 56
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 56
    assert torch.equal(
        cache.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(full0), swa0
    )
    assert not cache.flexkv_connector.batches

    cache.check_hicache_events()
    assert len(cache.flexkv_connector.batches) == 1
    assert len(cache.flexkv_connector.batches[0]) == 2
    assert cache._pending_store_admission is not None
    assert not cache._inflight_store_requests
    cache.check_hicache_events()
    assert cache._pending_store_admission is None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 56
    cache.flexkv_connector.completed = list(cache._inflight_store_requests)
    cache.check_hicache_events()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64
    assert not cache._inflight_store_nodes
    assert not cache._inflight_store_requests
    assert cache._host_transfer_moves_allowed()


@pytest.mark.parametrize("state", ["copying", "awaiting-admission", "launched"])
def test_abort_does_not_release_swa_store_or_reuse_its_mapping(state):
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    full, swa = checkpoint(4)
    pending = next(iter(cache._pending_store_copies.values()))
    event = _StoreReadyEvent()
    pending.ready_event = event
    cache.check_hicache_events()
    assert not cache.flexkv_connector.batches
    if state in ("awaiting-admission", "launched"):
        event.ready = True
        cache.check_hicache_events()
        assert cache._pending_store_admission is not None
    if state == "launched":
        cache.check_hicache_events()
        assert cache._pending_store_admission is None
        assert pending.store_key in cache._inflight_store_requests
    cache.release_aborted_request(req.cache_request_handle)
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 60
    assert torch.equal(pending.swa_indices, swa)
    assert torch.equal(pending.kv_indices, full)
    assert pending.store_key in cache._inflight_store_nodes
    assert not cache._host_transfer_moves_allowed()
    if state == "awaiting-admission":
        cache.flexkv_connector.admission_ready = False
        admission = cache._pending_store_admission
        cache.check_hicache_events()
        assert cache._pending_store_admission is admission
        assert admission.requests[0] is pending
        assert len(cache.flexkv_connector.polls) == 1
        assert not cache._inflight_store_requests
        cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
        assert cache.token_to_kv_pool_allocator.swa_available_size() == 60
        assert torch.equal(
            cache.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(full), swa
        )
        cache.flexkv_connector.admission_ready = True
    event.ready = True
    cache.check_hicache_events()
    cache.check_hicache_events()
    assert len(cache.flexkv_connector.batches) == 1
    cache.flexkv_connector.completed = [pending.store_key]
    cache.check_hicache_events()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


def test_staging_submits_only_common_ready_prefix_and_owns_token_buffer():
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)
    checkpoint(8)
    queued = list(cache._pending_store_copies.values())
    # Neither advancing Req's input nor reusing its pool row may alter snapshots.
    req.origin_input_ids[0] = 99
    cache.req_to_token_pool.req_to_token[0, :8] = 0
    cache.flexkv_connector.ready_limit = 1
    cache.check_hicache_events()
    batch = cache.flexkv_connector.batches[0]
    assert len(batch) == 1
    assert batch[0]["rid"] == queued[0].store_key
    assert list(batch[0]["token_ids"]) == list(range(4))
    assert not batch[0]["token_ids"].flags.writeable
    assert torch.equal(batch[0]["kv_indices"], queued[0].kv_indices)
    assert bool((batch[0]["kv_indices"] > 0).all())
    assert len(cache._pending_store_copies) == 1
    cache.flexkv_connector.ready_limit = None
    cache.check_hicache_events()
    assert cache.flexkv_connector.batches[1][0]["rid"] == queued[1].store_key
    cache.reset()
    assert not cache._pending_store_launches
    assert not cache._pending_store_copies
    assert cache._pending_store_admission is None
    assert not cache._inflight_store_requests
    assert not cache._inflight_store_nodes


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_pending_reservation_spans_ticks_then_advances_each_ordered_batch_once(backend):
    cache, req, checkpoint = _make_real_storing_swa_cache(backend)
    connector = cache.flexkv_connector
    connector.admission_ready = False
    checkpoint(4)
    checkpoint(8)
    first, second = cache._pending_store_copies.values()

    cache.check_hicache_events()
    admission = cache._pending_store_admission
    handle = admission.handle
    assert admission.requests[0] is first
    assert admission.requests[1] is second
    assert not connector.polls  # Submission never waits for its own reservation.
    assert not cache._pending_store_copies
    assert not cache._inflight_store_requests
    full_snapshot = first.cpu_indices
    swa_snapshot = first.cpu_swa_indices
    assert connector.batches[0][0]["kv_indices"] is full_snapshot
    assert connector.batches[0][0]["swa_indices"] is swa_snapshot

    checkpoint(12)
    third = next(iter(cache._pending_store_copies.values()))
    req.origin_input_ids[0] = 99
    for tick in range(1, 3):
        cache.check_hicache_events()
        assert connector.polls == [handle] * tick
        assert connector.ready_polls == [[first.store_key, second.store_key]]
        assert len(connector.batches) == 1
        assert cache._pending_store_admission is admission
        assert first.cpu_indices is full_snapshot
        assert first.cpu_swa_indices is swa_snapshot
        assert list(first.token_ids) == list(range(4))
        assert not first.token_ids.flags.writeable
        assert list(cache._pending_store_copies) == [third.store_key]
        assert third.cpu_indices is not None
        assert not cache._pending_store_launches
        assert not cache._inflight_store_requests
        assert not cache._host_transfer_moves_allowed()
        assert len(cache._inflight_store_nodes) == 3

    connector.admission_ready = True
    connector.admission_task_ids = [-1, 41]
    cache.check_hicache_events()
    assert connector.polls == [handle] * 3
    assert len(connector.admitted) == 1
    assert connector.admitted[0] is connector.batches[0]
    assert first.store_key not in cache._inflight_store_nodes
    assert list(cache._inflight_store_requests) == [second.store_key]
    assert cache._inflight_store_requests[second.store_key] is second
    assert connector.ready_polls[-1] == [third.store_key]
    assert len(connector.batches) == 2
    next_admission = cache._pending_store_admission
    assert next_admission.handle is not handle
    assert next_admission.requests[0] is third
    assert connector.batches[1][0]["rid"] == third.store_key
    assert not cache._pending_store_copies
    assert not cache._host_transfer_moves_allowed()

    connector.admission_task_ids = [42]
    cache.check_hicache_events()
    assert connector.polls == [handle] * 3 + [next_admission.handle]
    assert len(connector.batches) == len(connector.admitted) == 2
    assert cache._pending_store_admission is None
    assert list(cache._inflight_store_requests) == [second.store_key, third.store_key]
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    connector.completed = [second.store_key, third.store_key]
    cache.check_hicache_events()
    assert len(connector.polls) == 4
    assert not cache._inflight_store_nodes
    assert not cache._inflight_store_requests
    assert cache._host_transfer_moves_allowed()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


@pytest.mark.parametrize("hook", ["reset", "release_host_resources"])
def test_pending_reservation_cleanup_fences_d2h_and_drains_before_unlock(hook):
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    connector = cache.flexkv_connector
    connector.admission_ready = False
    checkpoint(4)
    cache.check_hicache_events()
    admission = cache._pending_store_admission
    pending = admission.requests[0]
    full_snapshot = pending.cpu_indices
    swa_snapshot = pending.cpu_swa_indices
    checkpoint(8)
    cache.check_hicache_events()
    staged = next(iter(cache._pending_store_copies.values()))
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    copy_event = _StoreReadyEvent()
    order = []
    drained = False
    original_reset = connector.reset
    original_release = cache._inner_cache.dec_lock_ref

    def fence_copy():
        order.append("copy")
        copy_event.synchronize()

    def drain():
        nonlocal drained
        assert copy_event.fenced
        assert order == ["copy"]
        assert cache._pending_store_admission is admission
        assert connector.pending_admission is admission.handle
        assert pending.cpu_indices is full_snapshot
        assert pending.cpu_swa_indices is swa_snapshot
        assert cache._pending_store_copies[staged.store_key] is staged
        assert len(cache._inflight_store_nodes) == 2
        assert not cache._host_transfer_moves_allowed()
        assert cache.token_to_kv_pool_allocator.swa_available_size() == 56
        original_reset()
        drained = True
        order.append("connector")

    def release(node, params):
        assert drained
        assert copy_event.fenced
        order.append("unlock")
        return original_release(node, params)

    cache.store_stream = SimpleNamespace(synchronize=fence_copy)
    cache.token_to_kv_pool_host = SimpleNamespace(destroy=lambda: None)
    connector.reset = drain
    with patch.object(cache._inner_cache, "dec_lock_ref", side_effect=release):
        getattr(cache, hook)()
    assert order == ["copy", "connector", "unlock", "unlock"]
    assert cache._pending_store_admission is None
    assert not cache._pending_store_launches
    assert not cache._pending_store_copies
    assert not cache._inflight_store_requests
    assert not cache._inflight_store_nodes
    assert cache._host_transfer_moves_allowed()
    assert connector.pending_admission is None
    assert connector.reset_count == 1
    if hook == "reset":
        # Scheduler.flush_cache resets the tree, then clears its allocator.
        cache.token_to_kv_pool_allocator.clear()
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


@pytest.mark.parametrize("failure", ["submit", "poll", "result-count"])
def test_failed_batch_retains_source_ownership_until_fenced_reset(failure):
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)
    pending = next(iter(cache._pending_store_copies.values()))

    def fail_launch(_batch=None):
        raise RuntimeError("DMA ownership unknown")

    if failure == "submit":
        cache.flexkv_connector.submit_store_kv_batch = fail_launch
    else:
        cache.check_hicache_events()
        if failure == "poll":
            cache.flexkv_connector.poll_store_kv_batch = fail_launch
        else:
            cache.flexkv_connector.admission_task_ids = [0, -1]
    with pytest.raises(RuntimeError, match="DMA ownership unknown|invalid result count"):
        cache.check_hicache_events()
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 60
    # An uncertain partial launch may still notify completion. The failure
    # latch must prevent that notification from releasing a source receipt.
    cache.flexkv_connector.completed = [pending.store_key]
    with pytest.raises(RuntimeError, match="reset is required"):
        cache.check_hicache_events()
    assert cache.flexkv_connector.completed == [pending.store_key]
    assert pending.store_key in cache._inflight_store_nodes
    assert cache._store_submission_failed
    original_reset = cache.flexkv_connector.reset
    cache.flexkv_connector.reset = fail_launch
    with pytest.raises(RuntimeError, match="DMA ownership unknown"):
        cache.reset()
    assert cache._store_submission_failed
    assert pending.store_key in cache._inflight_store_nodes
    cache.flexkv_connector.reset = original_reset
    cache.reset()
    assert cache.flexkv_connector.reset_count == 1
    assert not cache._inflight_store_nodes
    assert not cache._pending_store_copies
    assert cache._pending_store_admission is None
    assert not cache._store_submission_failed


@pytest.mark.parametrize("bad", ["full-duplicate", "full-offset", "swa-partial"])
def test_staged_mapping_validation_rejects_invalid_real_store_snapshot(bad):
    cache, _, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(8)
    pending = next(iter(cache._pending_store_copies.values()))
    if bad == "full-duplicate":
        pending.cpu_indices[4:] = pending.cpu_indices[:4]
    elif bad == "full-offset":
        pending.cpu_indices[1] += 1
    else:
        pending.cpu_swa_indices[-1] = 0
    with pytest.raises(RuntimeError, match="invalid GPU slot mapping|partial SWA page"):
        cache._validate_store_mapping(pending)
    cache.reset()


def test_ready_poll_never_passes_an_unready_head_store():
    cache, _, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)
    checkpoint(8)
    pending = list(cache._pending_store_copies.values())
    events = [_StoreReadyEvent(), _StoreReadyEvent()]
    events[1].ready = True
    for item, event in zip(pending, events):
        item.ready_event = event
    cache.check_hicache_events()
    assert not cache.flexkv_connector.batches
    assert len(cache._pending_store_copies) == 2
    events[0].ready = True
    cache.check_hicache_events()
    assert len(cache.flexkv_connector.batches) == 1
    assert [store["rid"] for store in cache.flexkv_connector.batches[0]] == [
        item.store_key for item in pending
    ]
    cache.reset()


@pytest.mark.parametrize("finish", ["completion", "reset", "release_host_resources"])
def test_store_gate_blocks_real_compaction_and_preserves_previous_owner(finish):
    helpers = _load_sibling_test_module("test_unified_float_move_gate")
    build_geometry, payload, snapshot = (
        helpers.build_geometry,
        helpers.payload,
        helpers.snapshot,
    )

    cache, _, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)
    # Use the established fragmented three-ended geometry to exercise actual
    # physical moves. The real radix store lifecycle drives its movement gate;
    # no mocked moves_blocked/compaction method stands in for the allocator.
    allocator, kv_pool, mamba_pool = build_geometry(
        1, (1, 1), True, "swa_internal", False
    )
    previous_owner = {"ready": False}
    allocator.set_host_transfer_move_gate(lambda: previous_owner["ready"])
    cache.token_to_kv_pool_allocator = allocator
    cache._install_store_move_gate()
    member = allocator.swa_attn_allocator
    before = snapshot(allocator)
    saved = payload(allocator, kv_pool, mamba_pool)

    def assert_blocked():
        assert all(item.moves_blocked() for item in allocator._move_gate_targets())
        assert member.compact_holes(retreat_side="low") == 0
        assert snapshot(allocator) == before

    assert_blocked()  # mapping copy already owns its source receipt
    previous_owner["ready"] = True
    event = _StoreReadyEvent()
    pending = next(iter(cache._pending_store_copies.values()))
    pending.ready_event = event
    cache.check_hicache_events()
    assert_blocked()  # staged mapping not ready
    event.ready = True
    cache.check_hicache_events()
    assert cache._pending_store_admission is not None
    assert_blocked()  # reservation has not been polled yet
    previous_owner["ready"] = False
    if finish == "completion":
        cache.check_hicache_events()
        assert cache._pending_store_admission is None
        assert_blocked()  # launched DMA still owns source slots
        cache.flexkv_connector.completed = list(cache._inflight_store_requests)
        cache.check_hicache_events()
    else:
        original_reset = cache.flexkv_connector.reset

        def drain():
            assert not cache._host_transfer_moves_allowed()
            assert_blocked()
            original_reset()

        cache.flexkv_connector.reset = drain
        cache.token_to_kv_pool_host = SimpleNamespace(destroy=lambda: None)
        getattr(cache, finish)()
    assert cache._host_transfer_moves_allowed()
    assert_blocked()  # pre-existing transfer owner still blocks relocation
    previous_owner["ready"] = True
    assert not any(item.moves_blocked() for item in allocator._move_gate_targets())
    assert member.compact_holes(retreat_side="low") > 0
    for pool_member, buf, indices, values in saved:
        assert torch.equal(buf[pool_member.translate_kv_loc(indices)], values)


def test_rejected_store_batch_releases_sources_and_keeps_serving():
    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)
    pending = next(iter(cache._pending_store_copies.values()))
    pending.cpu_indices[0] += 1
    # The collective preflight rejects every rank before any reservation, so
    # the batch is dropped instead of wedging the scheduler until reset.
    cache.check_hicache_events()
    assert not cache.flexkv_connector.batches
    assert not cache._store_submission_failed
    assert not cache._pending_store_copies
    assert not cache._inflight_store_nodes
    assert cache._host_transfer_moves_allowed()
    # A later valid store still flows through the normal admission path.
    cache.check_hicache_events()
    checkpoint(8)
    cache.check_hicache_events()
    assert len(cache.flexkv_connector.batches) == 1
    cache.check_hicache_events()  # Admission poll publishes the launch.
    assert cache._inflight_store_requests
    cache.flexkv_connector.completed = list(cache._inflight_store_requests)
    cache.check_hicache_events()
    assert not cache._inflight_store_nodes
    # Only the request's own lock remains; releasing it frees every slot.
    cache._inner_cache.unlock(req.lock)
    req.lock = None
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert cache.token_to_kv_pool_allocator.full_available_size() == 64
    assert cache.token_to_kv_pool_allocator.swa_available_size() == 64


def test_non_preflight_submission_error_retains_sources_until_reset():
    cache, _, checkpoint = _make_real_storing_swa_cache("python")
    checkpoint(4)

    def fail(stores):
        raise RuntimeError("reservation outcome unknown")

    cache.flexkv_connector.submit_store_kv_batch = fail
    with pytest.raises(RuntimeError, match="outcome unknown"):
        cache.check_hicache_events()
    assert cache._store_submission_failed
    assert cache._pending_store_copies and cache._inflight_store_nodes
    with pytest.raises(RuntimeError, match="reset is required"):
        cache.check_hicache_events()
    cache.reset()
    assert not cache._inflight_store_nodes


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("enabled", [True, False])
def test_swa_branch_repair_stores_branch_point_snapshot(backend, enabled):
    """A+B cached, A+C diverges at |A|: the repaired window is stored at |A|."""
    helpers = _load_sibling_test_module("test_rust_tree_core_integration")
    _key, _swa_cache = helpers._key, helpers._swa_cache

    inner, allocator = _swa_cache(window=4, page_size=4, backend=backend)

    def allocate_pages(length):
        full = allocator.full_attn_allocator.alloc(length)
        swa = allocator.swa_attn_allocator.alloc(length)
        allocator.set_full_to_swa_mapping(full, swa)
        return full

    # Earlier turn A+B = [0, 12): only its trailing page keeps SWA.
    old = allocate_pages(12)
    allocator.free_swa(old[:8])
    inner.insert(
        InsertParams(
            key=_key(range(12)),
            value=old,
            component_evicted_seqlens={ComponentType.SWA: 8},
        )
    )
    tokens = list(range(8)) + list(range(100, 108))
    req = Req("branch", "", array("q", tokens), SamplingParams(max_new_tokens=1))
    req.refresh_fill_ids()
    req.kv.req_pool_idx = 0
    matched = inner.match_prefix(MatchPrefixParams(key=_key(tokens), req=req))
    assert matched.device_prefix_len == 0
    assert matched.swa_branching_seqlen == 8
    req.prefix_len = 0
    req.last_node = matched.last_device_node
    req.swa_branching_seqlen = matched.swa_branching_seqlen

    cache, _, _, _ = _make_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = inner.req_to_token_pool
    cache.token_to_kv_pool_allocator = allocator
    cache.supports_swa = inner.supports_swa
    cache._load_markers.clear()
    cache.flexkv_connector = _DeferredStoreConnector()
    cache._swa_grid_tokens = 0
    cache._swa_branch_snapshot = enabled

    full = allocate_pages(16)
    inner.req_to_token_pool.write((0, slice(0, 16)), full)
    req.extend_end = 16
    req.kv.kv_committed_len = 16
    cache.checkpoint(req, up_to=16)

    # The inner insert stopped at the branch and repaired its SWA window.
    assert req.swa_branching_seqlen is None
    assert req.kv.cache_protected_len == 8
    pending = list(cache._pending_store_copies.values())
    if not enabled:
        assert not pending
        return
    assert len(pending) == 1
    store = pending[0]
    assert list(store.token_ids) == tokens[:8]
    assert torch.equal(store.kv_indices, inner.req_to_token_pool.req_to_token[0, :8])
    # The trailing page carries live SWA: FlexKV mounts it at block |A|.
    assert bool((store.swa_indices[-4:] > 0).all())
    assert torch.equal(
        allocator.translate_loc_from_full_to_swa(store.kv_indices[-4:]),
        store.swa_indices[-4:],
    )
    # The store receipt pins the branch node until FlexKV finishes the D2H.
    assert store.store_key in cache._inflight_store_nodes


def test_immutable_request_snapshot_reuses_storage_and_survives_append():
    import numpy as np
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
        FlexKVCacheLifecycleMixin,
    )

    cache = FlexKVCacheLifecycleMixin()
    req = SimpleNamespace(origin_input_ids=array("q", range(5)), output_ids=array("q"))
    first = cache._request_token_snapshot(req, 4)
    again = cache._request_token_snapshot(req, 4)
    assert np.shares_memory(first, again)
    assert first.dtype == np.int64 and first.flags.c_contiguous
    assert not first.flags.writeable
    with pytest.raises(ValueError):
        first.setflags(write=True)
    req.output_ids.append(5)
    grown = cache._request_token_snapshot(req, 6)
    assert list(first) == list(range(4))
    assert list(grown) == list(range(6))
    assert not np.shares_memory(first, grown)
    req.origin_input_ids = array("q", range(10, 15))
    replaced = cache._request_token_snapshot(req, 6)
    assert list(replaced) == [10, 11, 12, 13, 14, 5]
    bigram = cache._request_token_snapshot(req, 4, True)
    assert list(bigram) == [(i << 32) | (i + 1) for i in range(10, 14)]


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_finished_draft_full_only_release_stores_canonical_prefix(backend, duplicate):
    from sglang.srt.environ import envs
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH
    from sglang.srt.mem_cache.common import release_kv_cache

    cache, req, _ = _make_real_storing_swa_cache(backend)
    inner, allocator = cache._inner_cache, cache.token_to_kv_pool_allocator
    cache._rebuild_draft_swa = True
    cache._target_uses_request_window = True
    cache._swa_grid_tokens = 0
    canonical = None
    if duplicate:
        canonical = allocator.full_attn_allocator.alloc(8)
        inner.insert(
            InsertParams(
                key=RadixKey(array("q", range(8))),
                value=canonical,
                component_evicted_seqlens={ComponentType.SWA: 8},
            )
        )
    row = allocator.full_attn_allocator.alloc(12)
    req.origin_input_ids = array("q", range(8))
    req.output_ids.extend(range(8, 12))
    req.refresh_fill_ids()
    req.finished_reason = FINISH_LENGTH(4)
    req.extend_end = req.kv.kv_committed_len = req.kv.kv_allocated_len = 12
    req.kv.set_evicted_seqlen(ComponentType.SWA, 12)
    req.lock = inner.lock(req.last_node)
    (req.kv.req_pool_idx,) = inner.req_to_token_pool.alloc([req])
    pool_idx = req.kv.req_pool_idx
    inner.req_to_token_pool.write((pool_idx, slice(0, 12)), row)
    expected = torch.cat((canonical, row[8:])) if duplicate else row
    with (
        envs.SGLANG_FLEXKV_REUSE_FINISHED_INSERT_MATCH.override(False),
        patch.object(inner, "checkpoint", wraps=inner.checkpoint) as checkpoint,
        patch.object(inner, "match_prefix", wraps=inner.match_prefix) as mixed_match,
    ):
        release_kv_cache(req, cache, checkpoint=True)
        checkpoint.assert_called_once_with(req, up_to=12, full_device_only=True)
        mixed_match.assert_not_called()
    assert req.kv.is_kv_released
    assert req.lock is None
    assert req.kv.cache_protected_len == 12
    assert torch.equal(inner.req_to_token_pool.req_to_token[pool_idx, :12], expected)
    assert torch.equal(inner.path_device_indices(req.last_node), expected)
    assert allocator.full_available_size() == 52
    assert allocator.swa_available_size() == 64
    assert bool((allocator.translate_loc_from_full_to_swa(expected) == 0).all())
    key = RadixKey(array("q", range(12)))
    assert inner.match_prefix(MatchPrefixParams(key=key)).device_prefix_len == 0
    assert inner.tree_core.match_full_device_prefix(key)[0] == 12
    pending = next(iter(cache._pending_store_copies.values()))
    assert list(pending.token_ids) == list(range(12))
    assert torch.equal(pending.kv_indices, expected)
    assert torch.equal(pending.cpu_indices, expected)
    assert pending.swa_indices is None
    assert pending.store_key in cache._inflight_store_nodes
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert allocator.full_available_size() == 52
    cache.check_hicache_events()
    cache.check_hicache_events()
    stores = cache.flexkv_connector.admitted[0]
    assert len(stores) == 1
    assert list(stores[0]["token_ids"]) == list(range(12))
    assert torch.equal(stores[0]["kv_indices"], expected)
    assert stores[0]["swa_indices"] is None
    assert pending.store_key in cache._inflight_store_requests
    cache.release_aborted_request(req.cache_request_handle)
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert allocator.full_available_size() == 52
    cache.flexkv_connector.completed = [pending.store_key]
    cache.check_hicache_events()
    assert not cache._inflight_store_nodes
    assert not cache._inflight_store_requests
    cache.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert allocator.full_available_size() == 64
    assert allocator.swa_available_size() == 64
    cache.reset()
    assert allocator.full_available_size() == 64


def _make_finished_store_cache(backend, eagle=False):
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy", page_size=4))
    allocator = PagedTokenToKVPoolAllocator(64, 4, torch.float16, "cpu", None, False)
    rows = ReqToTokenPool(4, 64, "cpu", enable_memory_saver=False)
    inner = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=rows,
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            tree_components=(ComponentType.FULL,),
            tree_core_backend=backend,
            is_eagle=eagle,
        )
    )
    cache, _, _, _ = _make_layerwise_restore()
    cache._inner_cache = inner
    cache.req_to_token_pool = rows
    cache.token_to_kv_pool_allocator = allocator
    cache.flexkv_connector = _DeferredStoreConnector()
    cache._load_markers.clear()
    cache._swa_grid_tokens = 0
    return cache, inner, allocator


@pytest.mark.parametrize("backend", ["python", "rust"])
@pytest.mark.parametrize("duplicate", [False, True])
def test_finished_checkpoint_reuses_canonical_pages_and_pins_prompt_split(
    backend, duplicate
):
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH

    cache, inner, allocator = _make_finished_store_cache(backend)
    canonical = None
    if duplicate:
        canonical = allocator.alloc(8)
        inner.insert(InsertParams(key=RadixKey(array("q", range(8))), value=canonical))
    row = allocator.alloc(12)
    req = Req("finished", "", array("q", range(8)), SamplingParams(max_new_tokens=4))
    req.output_ids.extend(range(8, 12))
    req.refresh_fill_ids()
    req.finished_reason = FINISH_LENGTH(4)
    req.kv.req_pool_idx = 0
    req.kv.kv_committed_len = 12
    req.extend_end = 12
    req.last_node = inner.root_node_handle()
    inner.req_to_token_pool.write((0, slice(0, 12)), row)
    original_match = inner.tree_core.match_prefix
    inner.tree_core.match_prefix = MagicMock(wraps=original_match)
    inner.match_prefix = MagicMock(wraps=inner.match_prefix)
    cache.checkpoint(req, up_to=12)
    inner.tree_core.match_prefix.assert_not_called()
    inner.match_prefix.assert_not_called()
    pending = next(iter(cache._pending_store_copies.values()))
    expected = torch.cat((canonical, row[8:])) if duplicate else row
    torch.testing.assert_close(pending.kv_indices, expected)
    oracle = original_match(MatchPrefixParams(key=RadixKey(array("q", range(12)))))
    assert pending.kv_indices.numel() == oracle.device_prefix_len
    assert req.last_node == oracle.last_device_node
    path = inner.tree_core.collect_path_info((req.last_node,))[0]
    assert [node.path_end - node.path_start for node in path] == [8, 4]
    inner.unlock(req.lock)
    req.lock = None
    assert cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted == 0
    cache._release_store_lock(pending.store_key)
    assert cache.evict(EvictParams(num_tokens=64)).num_tokens_evicted == 12
    assert allocator.available_size() == 64


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_finished_bigram_checkpoint_preserves_boundary_in_store_key(backend):
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH

    cache, inner, allocator = _make_finished_store_cache(backend, eagle=True)
    row = allocator.alloc(12)
    req = Req(
        "eagle-finished", "", array("q", range(9)), SamplingParams(max_new_tokens=4)
    )
    req.output_ids.extend(range(9, 13))
    req.refresh_fill_ids()
    req.finished_reason = FINISH_LENGTH(4)
    req.kv.req_pool_idx = 0
    req.kv.kv_committed_len = 12
    req.extend_end = 13
    req.last_node = inner.root_node_handle()
    inner.req_to_token_pool.write((0, slice(0, 12)), row)
    inner.tree_core.match_prefix = MagicMock(wraps=inner.tree_core.match_prefix)
    cache.checkpoint(req, up_to=13)
    inner.tree_core.match_prefix.assert_not_called()
    pending = next(iter(cache._pending_store_copies.values()))
    assert list(pending.token_ids) == [(i << 32) | (i + 1) for i in range(12)]
    torch.testing.assert_close(pending.kv_indices, row)


@pytest.mark.parametrize("checker", [False, True])
def test_finished_checkpoint_switch_and_rank_checker_preserve_fallback(checker):
    from sglang.srt.environ import envs
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH

    cache, req, checkpoint = _make_real_storing_swa_cache("python")
    req.finished_reason = FINISH_LENGTH(1)
    req.output_ids.append(12)
    req.refresh_fill_ids()
    inner = cache._inner_cache
    inner.tree_core.match_prefix = MagicMock(wraps=inner.tree_core.match_prefix)
    with envs.SGLANG_FLEXKV_REUSE_FINISHED_INSERT_MATCH.override(checker):
        with envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.override(checker):
            checkpoint(12)
    assert inner.tree_core.match_prefix.call_count >= 1


def _seed_batch_eviction_cache(swa=False):
    if swa:
        wrapper, _, _ = _make_real_storing_swa_cache("python")
        native = wrapper._inner_cache
        allocator = native.token_to_kv_pool_allocator
        full, peers = allocator.full_attn_allocator, allocator.swa_attn_allocator
    else:
        _, native, allocator = _make_finished_store_cache("python")
        full, peers = allocator, None
    for key in range(15):
        slots = full.alloc(4)
        if peers is not None:
            allocator.set_full_to_swa_mapping(slots, peers.alloc(4))
        native.insert(InsertParams(key=RadixKey(array("q", [key] * 4)), value=slots))
    return native, full, peers


@pytest.mark.parametrize("swa", [False, True])
@pytest.mark.parametrize("targeted", [False, True])
def test_batch_eviction_returns_each_pool_once_in_serial_order(swa, targeted):
    actual, full, peers = _seed_batch_eviction_cache(swa)
    reference, expected_full, expected_peers = _seed_batch_eviction_cache(swa)
    full.free_page_ids = MagicMock(wraps=full.free_page_ids)
    if peers is not None:
        peers.free_page_ids = MagicMock(wraps=peers.free_page_ids)
    for _ in range(12):
        reference.evict(EvictParams(num_tokens=4))
    params = EvictParams(num_tokens=48)
    result = actual.evict_for_alloc(params) if targeted else actual.evict(params)
    assert result.num_tokens_evicted == 48
    assert result.swa_num_tokens_evicted == (48 if swa else 0)
    full.free_page_ids.assert_called_once()
    if peers is not None:
        peers.free_page_ids.assert_called_once()
    for pool, expected in ((full, expected_full), (peers, expected_peers)):
        if pool is not None:
            assert pool.available_size() == expected.available_size() == 52
            torch.testing.assert_close(
                pool.get_all_free_pages(), expected.get_all_free_pages()
            )
    actual.evict(EvictParams(num_tokens=64, swa_num_tokens=64))
    assert full.available_size() == 64
    if peers is not None:
        assert peers.available_size() == 64


def test_batch_eviction_exception_drains_before_cursor_end():
    native, full, _ = _seed_batch_eviction_cache()
    full.free_page_ids = MagicMock(wraps=full.free_page_ids)
    tree = native.tree_core
    advance, finish = tree.evict_device_next_node, tree.evict_device_end

    def interrupted(component, tracker):
        if tracker[ComponentType.FULL] == 8:
            raise RuntimeError("eviction interrupted")
        return advance(component, tracker)

    def ended(component):
        full.free_page_ids.assert_called_once()
        assert full.available_size() == 12
        finish(component)

    tree.evict_device_next_node = interrupted
    tree.evict_device_end = MagicMock(side_effect=ended)
    with pytest.raises(RuntimeError, match="eviction interrupted"):
        native.evict(EvictParams(num_tokens=64))
    tree.evict_device_end.assert_called_once_with(ComponentType.FULL)


def test_custom_capacity_eviction_flushes_each_cross_pool_gain():
    native, full, _ = _seed_batch_eviction_cache()
    native.token_to_kv_pool_allocator = SimpleNamespace(
        available_size=lambda: 2 * full.available_size(),
        free_segment=MagicMock(wraps=full.free_segment),
    )
    tracker = {ComponentType.FULL: 0}
    native._evict_components(
        {ComponentType.FULL: 64},
        tracker,
        {ComponentType.FULL: (ComponentType.FULL, 120)},
    )
    assert tracker[ComponentType.FULL] == 56
    assert full.available_size() == 60
    assert native.token_to_kv_pool_allocator.free_segment.call_count == 14


@pytest.mark.parametrize(
    "dead_ancestor,valid_ancestor,tail,expected",
    [
        (False, True, 4, 12),
        (True, False, 8, 16),
        (True, False, 4, 0),
        (True, True, 4, 8),
    ],
)
def test_inserted_swa_match_preserves_root_to_leaf_validator_order(
    dead_ancestor, valid_ancestor, tail, expected
):
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    allocator = MagicMock(spec=SWATokenToKVPoolAllocator)
    allocator.device = "cpu"
    allocator.page_size = 4
    allocator.swa_req_ring = False
    allocator.translate_loc_from_full_to_swa.side_effect = lambda indices: indices + 4
    native = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=ReqToTokenPool(1, 64, "cpu", enable_memory_saver=False),
            token_to_kv_pool_allocator=allocator,
            page_size=4,
            sliding_window_size=8,
            tree_components=(ComponentType.FULL, ComponentType.SWA),
            tree_core_backend="python",
        )
    )

    def seed(end, protected=0, evicted=0):
        return native.insert(
            InsertParams(
                key=RadixKey(array("q", range(end))),
                value=torch.arange(4, 4 + end),
                prev_prefix_len=protected,
                component_evicted_seqlens={ComponentType.SWA: evicted},
            )
        )

    prefix = 8
    if valid_ancestor:
        seed(prefix)
    if dead_ancestor:
        protected = prefix if valid_ancestor else 0
        prefix = 12 if valid_ancestor else prefix
        seed(prefix, protected, prefix)
    end = prefix + tail
    result = seed(end, prefix, prefix if dead_ancestor else 0)
    params = MatchPrefixParams(key=RadixKey(array("q", range(end))))
    reused = native.tree_core.match_inserted_prefix(
        params, result.last_device_node, end
    )
    oracle = native.match_prefix(params)
    assert reused is not None
    assert reused.device_prefix_len == oracle.device_prefix_len == expected
    assert reused.last_device_node == oracle.last_device_node
    assert reused.swa_branching_seqlen == oracle.swa_branching_seqlen


def test_encoder_replay_full_only_cp_vote_precedes_full_l1_return():
    cache, req, _, _ = _make_layerwise_restore()
    cache._target_uses_request_window = True
    cache.flexkv_connector._sync_ctx = SimpleNamespace(needs_sync=True)
    cache.flexkv_connector.agree_device_prefix_match.return_value = (0, None, 0)
    cache.flexkv_connector.lookup_kv.return_value = (7, 4)
    cache._inner_cache.supports_prefix_sharing.return_value = True
    cache._inner_cache.match_prefix.return_value = MatchResult(
        device_prefix_len=4,
        last_device_node=req.last_node,
        last_host_node=req.last_node,
        best_match_node=req.last_node,
        full_kv_hit_length=4,
    )
    key = RadixKey(array("q", range(4)))
    result = cache.match_prefix(MatchPrefixParams(key=key, req=req))
    cache.flexkv_connector.agree_device_prefix_match.assert_called_once_with(
        4, None, 4, rid=req.rid
    )
    assert result.device_prefix_len == 0
    assert result.host_hit_length == 4
    assert cache.flexkv_connector.lookup_kv.call_args.args[1].tolist() == [True] * 4


@pytest.mark.parametrize("rebuilt", [False, True])
def test_encoder_replay_draft_restore_stays_pending_until_checkpoint(rebuilt):
    cache, req, params, _ = _make_layerwise_restore()
    cache._target_uses_request_window = True
    cache._rebuild_draft_swa = True
    cache.supports_swa = lambda: True
    loaded, _ = cache.init_load_back(params)
    assert loaded == 4
    assert req._flexkv_draft_swa_restore_start == 0
    assert req._flexkv_swa_evicted_seqlen == 4
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 0
    cache.token_to_kv_pool_allocator.free_swa_segment.assert_not_called()
    if rebuilt:
        req._flexkv_swa_evicted_seqlen = 0
    cache._apply_restore_swa_boundary(req)
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == (0 if rebuilt else 4)
    assert not hasattr(req, "_flexkv_draft_swa_restore_start")
    assert not hasattr(req, "_flexkv_swa_evicted_seqlen")
    assert cache.token_to_kv_pool_allocator.free_swa_segment.call_count == int(not rebuilt)


def test_encoder_replay_abort_row_release_retires_restore_before_reset():
    cache, req, params, _ = _make_layerwise_restore()
    cache._target_uses_request_window = True
    cache._rebuild_draft_swa = True
    cache.supports_swa = lambda: True
    cache.init_load_back(params)
    lease = cache._restore_leases[_tracking_key(req.rid)]
    cache.release_aborted_request(req.cache_request_handle)
    assert lease.generation in cache._aborted_restore_leases
    cache.free_kv_row(req.kv, [(0, 4)])
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 4
    cache.token_to_kv_pool_allocator.free_swa_segment.assert_called_once()
    cache.on_release(req, checkpointed=False)
    assert not cache._restore_leases
    assert not cache._aborted_restore_leases
    assert req.pending_restore_slots is None
    cache._free_uncommitted_restores()
    cache.token_to_kv_pool_allocator.free.assert_not_called()


def test_request_window_never_registers_flexkv_swa_store_mapping():
    cache, _, _, _ = _make_layerwise_restore()
    cache._target_uses_request_window = True
    cache.supports_swa = lambda: True
    assert cache._flexkv_stores_swa is False


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("outcome", ["success", "failed", "unknown-ack", "abort"])
def test_mamba_private_restore_uses_physical_slot_and_fenced_ownership(deferred, outcome):
    cache, req, params, slots = _make_layerwise_restore()
    cache._mamba = SimpleNamespace(mamba_checkpoint_grid=4)
    cache._mamba_restores = {}
    cache.supports_swa = lambda: False
    connector = cache.flexkv_connector
    connector.enable_layerwise = False
    connector.defer_retrieve_wait = deferred
    connector._sync_ctx.needs_sync = False
    connector.sync_load_ready.side_effect = lambda ready: ready
    connector.retrieve_kv.return_value = 4
    connector.retrieve_kv_launch.return_value = True
    connector.flush_pending_retrieves.return_value = 0
    allocator = MagicMock()
    allocator.alloc.return_value = torch.tensor([9], dtype=torch.int64)
    cache.req_to_token_pool = SimpleNamespace(
        mamba_allocator=allocator,
        translate_mamba_indices=lambda value: value + 100,
    )
    req.kv.mamba_pool_idx = torch.tensor(3, dtype=torch.int64)
    req.kv.mamba_cow_src_index = torch.tensor([2], dtype=torch.int64)
    req.kv.mamba_needs_clear = True
    req.mamba_branching_seqlen = None
    marker = cache._load_markers[_tracking_key(req.rid)]
    marker.mamba_branching_seqlen = 8
    restore_call = connector.retrieve_kv_launch if deferred else connector.retrieve_kv
    if outcome == "unknown-ack":
        restore_call.side_effect = RuntimeError("unknown ack")
        with pytest.raises(RuntimeError, match="unknown ack"):
            cache.init_load_back(params)
        allocator.free.assert_not_called()
        assert req.kv.mamba_pool_idx.item() == 3
        assert req.mamba_branching_seqlen == 8
        assert len(cache._mamba_restores) == 1
    else:
        if outcome == "failed":
            if deferred:
                connector.flush_pending_retrieves.return_value = 1
            else:
                restore_call.return_value = 0
        loaded, _ = cache.init_load_back(params)
        if deferred:
            assert req.kv.mamba_pool_idx.item() == 3
            assert req.kv.mamba_cow_src_index is not None
            allocator.free.assert_not_called()
            if outcome == "abort":
                cache.release_aborted_request(req.cache_request_handle)
                allocator.free.assert_not_called()
                connector.release_pending.assert_not_called()
            if outcome == "failed":
                with pytest.raises(RuntimeError, match="did not complete"):
                    cache.seal_deferred_restores()
                assert len(cache._mamba_restores) == 1
                assert req.mamba_branching_seqlen == 8
            else:
                cache.seal_deferred_restores()
        if outcome == "success" or (outcome == "abort" and not deferred):
            assert req.kv.mamba_pool_idx.item() == 9
            assert req.kv.mamba_cow_src_index is None
            assert req.kv.mamba_needs_clear is False
            assert not cache._mamba_restores
        elif outcome == "failed" and not deferred:
            assert loaded == 0
            assert req.kv.mamba_pool_idx.item() == 3
            assert req.mamba_branching_seqlen == 8
            assert not cache._mamba_restores
        elif outcome == "abort":
            assert req.kv.mamba_pool_idx.item() == 3
            assert not cache._mamba_restores
    assert restore_call.call_args.kwargs == {"state_slot": 109}
    # State slots never enter the token allocator's lease.
    for lease in list(cache._restore_leases.values()) + list(cache._aborted_restore_leases.values()):
        assert lease.device_indices is slots


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("cow", [False, True])
def test_mamba_layerwise_seal_prevents_forward_cow_or_clear_over_restore(batched, cow):
    """Forward preparation must use the restored slot, never schedule an overwrite."""
    cache, req, params, slots = _make_layerwise_restore()
    cache._mamba = SimpleNamespace(mamba_checkpoint_grid=4)
    cache._mamba_restores = {}
    cache._batch_restore_mappings = batched
    cache._pending_layerwise_restore_rids = []
    connector = cache.flexkv_connector
    connector._sync_ctx.needs_sync = False
    connector.sync_load_ready.side_effect = lambda ready: ready
    connector.seal_layerwise_batch.return_value = 7
    allocator = MagicMock()
    allocator.alloc.return_value = torch.tensor([9], dtype=torch.int64)
    mapping = torch.zeros(3, dtype=torch.int64)
    cache.req_to_token_pool = SimpleNamespace(
        mamba_allocator=allocator,
        translate_mamba_indices=lambda value: value + 100,
        req_index_to_mamba_index_mapping=mapping,
    )
    req.kv.req_pool_idx = 2
    req.kv.mamba_pool_idx = torch.tensor(3, dtype=torch.int64)
    req.kv.mamba_cow_src_index = torch.tensor([2]) if cow else None
    req.kv.mamba_needs_clear = True
    cache._load_markers[_tracking_key(req.rid)].mamba_branching_seqlen = 8
    assert cache.init_load_back(params)[0] == 4
    assert req.kv.mamba_pool_idx.item() == 3
    assert connector.start_load_kv_layerwise.call_args.kwargs == {
        "state_slot": 109, **({"defer_launch": True} if batched else {})}
    assert cache.ready_to_load_host_cache() == 7
    assert req.kv.mamba_pool_idx.item() == mapping[2].item() == 9
    batch = SimpleNamespace()
    ScheduleBatch._collect_deferred_mamba_cow_and_clear(batch, [req])
    assert batch.mamba_cow_src_indices is None
    assert batch.mamba_cow_dst_indices is None
    assert batch.mamba_clear_indices is None
    assert len(cache._mamba_restores) == 1
    connector.wait_layerwise_load.assert_not_called()
    cache._require_mamba_restore_complete(req)
    assert not cache._mamba_restores
    allocator.free.assert_called_once()
    assert allocator.free.call_args.args[0].item() == 3
