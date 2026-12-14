"""Scheduler byte-window ownership without model or network services."""

from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.flexkv_prefetch_window import FlexKVPrefetchWindow


def request(name, tokens=16):
    return SimpleNamespace(cache_request_handle=name, tokens=tokens)


def cache(restoring=None, reject=None):
    calls = []
    restoring = restoring if restoring is not None else set()
    result = SimpleNamespace(
        has_uncommitted_restore=lambda req: req.cache_request_handle in restoring,
        prefetch_token_count=lambda req: req.tokens,
        terminate_prefetch=lambda handle: calls.append(("release", handle)),
    )

    def prefetch(req, max_tokens):
        calls.append(("start", req.cache_request_handle, max_tokens))
        return req.cache_request_handle != reject

    result.prefetch_request = prefetch
    return result, calls


def test_priority_window_truncates_at_whole_block_and_keeps_result_credit():
    window = FlexKVPrefetchWindow(4, 8, capacity_bytes=40)
    first, second = request("first"), request("second")
    tree, calls = cache()
    window.update([first, second], tree)
    assert calls == [("start", "first", 16), ("start", "second", 4)]
    assert window.reserved_bytes == 40
    window.update([first, second], tree)
    assert len(calls) == 2


def test_restore_lease_retains_credit_after_request_leaves_waiting_queue():
    restoring = set()
    window = FlexKVPrefetchWindow(4, 8, capacity_bytes=32)
    first, second = request("first"), request("second")
    tree, calls = cache(restoring)
    window.update([first], tree)
    restoring.add("first")
    window.update([second], tree)
    assert window.contains(first)
    assert not window.contains(second)
    restoring.clear()
    window.update([second], tree)
    assert window.contains(second)
    assert calls[-1] == ("start", "second", 16)


def test_failed_submission_has_no_fake_retained_reservation():
    window = FlexKVPrefetchWindow(4, 8, capacity_bytes=32)
    req = request("rejected")
    tree, _ = cache(reject="rejected")
    window.update([req], tree)
    assert not window.contains(req)
    assert window.reserved_bytes == 0


def test_sidecar_is_charged_and_changed_reservation_releases_old_request():
    window = FlexKVPrefetchWindow(4, 8, capacity_bytes=20, swa_slot_bytes=4)
    req = request("first")
    tree, calls = cache()
    window.update([req], tree)
    assert calls == [("start", "first", 8)]
    assert window.reserved_bytes == 20
    req.tokens = 4
    window.update([req], tree)
    assert calls[-2:] == [("release", "first"), ("start", "first", 4)]


def test_connector_uses_shared_sdk_actual_geometry():
    from flexkv.common.config import CacheConfig, ModelConfig
    from flexkv.prefetch.budget import resolve_prefetch_budget

    connector = SimpleNamespace(
        model_config=ModelConfig(num_layers=1, num_kv_heads=2, head_size=2),
        cache_config=CacheConfig(tokens_per_block=4, num_cpu_blocks=64),
        _swa_kv_pool=None,
    )
    expected = resolve_prefetch_budget(connector.model_config, connector.cache_config,
                                      swa_aware=False)
    window = FlexKVPrefetchWindow.from_connector(connector)
    assert window.capacity_bytes == expected.byte_limit
    assert window.block_bytes == expected.block_bytes


class Tree:
    def __init__(self, calls):
        self.calls = calls

    def has_uncommitted_restore(self, req):
        return getattr(req, "restoring", False)

    def prefetch_token_count(self, req):
        return req.tokens

    def terminate_prefetch(self, handle):
        self.calls.append(("release", handle))

    def prefetch_request(self, req, *, max_tokens):
        self.calls.append(("start", req.cache_request_handle, max_tokens))
        return True


class TicketTree(Tree):
    def __init__(self, calls):
        super().__init__(calls)
        self.next_ticket = 0
        self.snapshots = {}
        self.observations = 0

    def prefetch_request(self, req, *, max_tokens):
        super().prefetch_request(req, max_tokens=max_tokens)
        ticket = self.next_ticket
        self.next_ticket += 1
        return ticket

    def observe_prefetch_admissions(self, handles):
        self.observations += 1
        return {key: value for key, value in self.snapshots.items() if key in handles}


def test_delayed_capacity_returns_credit_and_retries_after_four_shared_rounds():
    calls, req = [], request("head")
    tree = TicketTree(calls)
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    window.update([req], tree)
    assert window.reserved_bytes == 20
    tree.snapshots[req.cache_request_handle] = SimpleNamespace(ticket=0, state="capacity_rejected")
    window.update([req], tree)
    assert window.reserved_bytes == 0
    assert calls[-1] == ("release", "head")
    for _ in range(3):
        window.update([req], tree)
    assert len([call for call in calls if call[0] == "start"]) == 1
    window.update([req], tree)
    assert len([call for call in calls if call[0] == "start"]) == 2
    assert window.reserved_bytes == 20
    window.update([req], tree)
    assert window.reserved_bytes == 20


def test_unknown_transport_keeps_credit_and_never_means_loaded_or_capacity():
    calls, req = [], request("head")
    tree = TicketTree(calls)
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    window.update([req], tree)
    tree.snapshots[req.cache_request_handle] = SimpleNamespace(ticket=0, state="transport_unknown")
    for _ in range(5):
        window.update([req], tree)
    assert calls == [("start", "head", 8)]
    assert window.reserved_bytes == 20
    assert window._capacity_retry_in == 0


def test_known_noncapacity_reject_does_not_hot_retry_same_request():
    calls, req = [], request("head")
    tree = TicketTree(calls)
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    window.update([req], tree)
    tree.snapshots[req.cache_request_handle] = SimpleNamespace(ticket=0, state="other_rejected")
    window.update([req], tree)
    window.update([req], tree)
    assert calls == [("start", "head", 8), ("release", "head")]
    assert window.reserved_bytes == 0
    replacement = request("head")
    window.update([replacement], tree)
    assert calls[-1] == ("start", "head", 8)


def test_active_restore_retains_credit_even_on_rejected_snapshot():
    calls, req = [], request("head")
    tree = TicketTree(calls)
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    window.update([req], tree)
    req.restoring = True
    tree.snapshots[req.cache_request_handle] = SimpleNamespace(ticket=0, state="capacity_rejected")
    window.update([], tree)
    assert window.reserved_bytes == 20 and calls == [("start", "head", 8)]
    req.restoring = False
    window.update([], tree, observe=False)
    assert window.reserved_bytes == 0


def test_refill_and_empty_cleanup_do_not_add_observation_collectives():
    calls, req = [], request("head")
    tree = TicketTree(calls)
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    window.update([req], tree)
    for _ in range(5):
        window.update([req], tree, observe=False)
    window.update([], tree, observe=False)
    assert tree.observations == 1
    assert window.reserved_bytes == 0


def test_none_enqueue_does_not_make_a_phantom_lease():
    window = FlexKVPrefetchWindow(4, 10, capacity_bytes=20)
    tree = Tree([])
    tree.prefetch_request = lambda *a, **kw: None
    window.update([request("head")], tree)
    assert window.reserved_bytes == 0


def test_scheduler_hook_is_after_sort_before_yield_not_in_copy_poll():
    import inspect
    from sglang.srt.managers.scheduler import Scheduler

    source = inspect.getsource(Scheduler._get_new_batch_prefill_raw)
    assert source.index("self.policy.calc_priority") < source.index("self._update_flexkv_prefetch_window")
    assert source.index("self._update_flexkv_prefetch_window") < source.index("self.should_yield_to_storage_prefetch")
    assert "window.contains" not in source
    assert "prefetch_window" not in inspect.getsource(Scheduler._drive_storage_prefetch)
    scheduler = SimpleNamespace(tree_cache=SimpleNamespace(flexkv_prefetch_window=SimpleNamespace(update=Mock())),
                                waiting_queue=[], enable_lora=False)
    Scheduler._update_flexkv_prefetch_window(scheduler, SimpleNamespace(reqs=[]), observe=False)
    scheduler.tree_cache.flexkv_prefetch_window.update.assert_called_once_with(
        [], scheduler.tree_cache, None, observe=False)


def test_adapter_clips_full_hash_chain_and_returns_ticket_zero():
    from array import array
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import FlexKVCacheLifecycleMixin

    class Cache(FlexKVCacheLifecycleMixin):
        pass

    cache = Cache()
    cache.page_size = 4
    cache.is_eagle = False
    cache.match_prefix = lambda params: SimpleNamespace(device_prefix_len=4)
    cache.flexkv_connector = SimpleNamespace(prefetch_async=Mock(return_value=0))
    req = SimpleNamespace(full_untruncated_fill_ids=array("q", range(12)),
                          cache_request_handle=CacheRequestHandle("req", 2), rid="req",
                          extra_key=None, cache_salt=None,
                          init_next_round_input=Mock(), _compute_max_prefix_len=lambda length: length)
    assert cache.prefetch_request(req, max_tokens=8) == 0
    args, kwargs = cache.flexkv_connector.prefetch_async.call_args
    assert list(args[1]) == list(range(8))
    assert kwargs["candidate_start_token"] == 4
    assert kwargs["sglang_req_id"] == "req"
    assert cache.prefetch_request(req, max_tokens=4) is False
    assert cache.flexkv_connector.prefetch_async.call_count == 1


def test_window_configuration_is_opt_in_and_requires_paired_owner(monkeypatch):
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import FlexKVCacheLifecycleMixin
    import sglang.srt.runtime_context as runtime

    class Cache(FlexKVCacheLifecycleMixin):
        pass

    cache = Cache()
    cache.flexkv_connector = SimpleNamespace(_prefetch_enabled=True, _chunked_prefetch=True,
                                             _admission_observation=False)
    monkeypatch.delenv("SGLANG_FLEXKV_BYTE_PREFETCH_WINDOW", raising=False)
    cache._configure_prefetch_window()
    assert cache.flexkv_prefetch_window is None
    monkeypatch.setenv("SGLANG_FLEXKV_BYTE_PREFETCH_WINDOW", "1")
    monkeypatch.setattr(runtime, "get_disagg", lambda: SimpleNamespace(disaggregation_mode="prefill"))
    monkeypatch.setattr(runtime, "get_parallel", lambda: SimpleNamespace(pp_size=1))
    import pytest
    with pytest.raises(RuntimeError, match="paired SDK"):
        cache._configure_prefetch_window()
