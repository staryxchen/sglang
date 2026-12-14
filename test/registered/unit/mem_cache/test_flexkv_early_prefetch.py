from array import array
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from sglang.srt.managers.flexkv_cpu_prefix_probe import FlexKVCpuPrefixProbe
from sglang.srt.managers.flexkv_prefetch_window import EarlyFlexKVPrefetchWindow
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import _request_key


def request(rid="r", attempt=0, length=8):
    return SimpleNamespace(
        cache_request_handle=CacheRequestHandle(rid, attempt),
        origin_input_ids=array("q", range(length + 1)),
        output_ids=[],
        session=None,
        extra_key=None,
        cache_salt=None,
        num_matched_prefix_tokens=0,
        restore=False,
    )


class Connector:
    is_prefetch_leader = True

    def __init__(self):
        self.started = []
        self.states = {}
        self.frames = []
        self.cancel_prefetch = Mock()
        self.release_prepared_cpu_prefix = Mock()

    def start_prefetch_local(self, rid, token_ids, **kwargs):
        ticket = len(self.started) + 1
        self.started.append((rid, array("q", token_ids), kwargs))
        self.states[rid] = dict(
            ticket=ticket,
            admission_state="admitted",
            terminal=False,
            reusable_end=0,
            spans=(),
        )
        return ticket

    def local_prefetch_snapshot(self, rid):
        return self.states.get(rid)

    def poll_prefetch_progress(self):
        pass

    def sync_early_prefetch(self, payload, *, retire_only=False):
        if retire_only:
            payload = {"entries": self.frames[-1].get("entries", {}) if self.frames else {}}
        self.frames.append(payload)
        return payload


class Tree:
    def __init__(self, connector):
        self.flexkv_connector = connector

    def make_early_cpu_prefix_query(self, req, rid):
        return rid, req.origin_input_ids[:-1], None

    def has_uncommitted_restore(self, req):
        return req.restore


def window(capacity=64):
    return EarlyFlexKVPrefetchWindow(4, 16, capacity_bytes=capacity)


def test_bootstrap_and_formal_admission_share_one_ticket():
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.prime_bootstrap([], [req], cache)
    assert len(connector.started) == 1
    assert connector.started[0][2]["bootstrap_query"] is True
    connector.states[_request_key(req.cache_request_handle)].update(
        terminal=True, reusable_end=8, spans=((0, 8),)
    )
    ledger.update([req], cache)
    assert len(connector.started) == 1
    assert ledger.reserved_bytes == 32
    assert ledger.ready_prefix_end(req.cache_request_handle) == 8
    assert len(connector.frames) == 1


def test_tokenizer_adoption_preserves_credit_and_avoids_second_query():
    connector = Connector()
    cache = Tree(connector)
    req = request()
    hint = SimpleNamespace(
        cache_request_handle=req.cache_request_handle,
        prefix=SimpleNamespace(tokens=req.origin_input_ids[:-1]),
    )
    ledger = window()
    assert (
        ledger.start_tokenizer_jobs(
            [(hint, _request_key(req.cache_request_handle), 8, None)], connector
        )
        == 1
    )
    ledger.adopt_tokenizer_job(hint, req)
    ledger.discard_tokenizer_job(hint)
    ledger.update([req], cache)
    assert len(connector.started) == 1
    connector.cancel_prefetch.assert_not_called()
    assert ledger.contains(req)
    assert ledger.reserved_bytes == 32


def test_foreground_waiters_take_priority_over_new_early_hints():
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    ledger.prime_bootstrap([request("formal")], [request("bootstrap")], cache)
    assert connector.started == []
    hint = SimpleNamespace(
        cache_request_handle=CacheRequestHandle("hint", 0),
        prefix=SimpleNamespace(tokens=array("q", range(8))),
    )
    assert ledger.start_tokenizer_jobs([(hint, "hint", 8, None)], connector) == 0


def test_no_l2_probe_is_required_for_long_formal_l3_request():
    connector = Connector()
    ledger = window(capacity=2_000_000)
    ledger.update([request(length=262148)], Tree(connector))
    assert len(connector.started) == 1
    assert connector.started[0][2]["bootstrap_query"] is False


def test_capacity_retry_uses_only_shared_rounds_and_not_refills():
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.update([req], cache)
    connector.states[_request_key(req.cache_request_handle)][
        "admission_state"
    ] = "capacity_rejected"
    ledger.update([req], cache)
    assert ledger.reserved_bytes == 0
    for _ in range(5):
        ledger.update([req], cache, observe=False)
    assert ledger._capacity_retry_in == 4
    for _ in range(3):
        ledger.update([req], cache)
    assert len(connector.started) == 1
    ledger.update([req], cache)
    assert len(connector.started) == 2


def test_unknown_keeps_credit_and_does_not_start_another_task(monkeypatch):
    now = 100.0
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS", "20")
    monkeypatch.setattr("time.monotonic", lambda: now)
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.update([req], cache)
    connector.states[_request_key(req.cache_request_handle)][
        "admission_state"
    ] = "transport_unknown"
    ledger.update([req], cache)
    assert ledger.reserved_bytes == 32
    assert len(connector.started) == 1
    assert not ledger.admission_should_wait(req.cache_request_handle)
    now += 0.021
    ledger.update([req], cache)
    assert not ledger.admission_should_wait(req.cache_request_handle)
    assert ledger.reserved_bytes == 32
    assert len(connector.started) == 1
    connector.cancel_prefetch.assert_not_called()


def test_bootstrap_ttl_is_bounded_even_without_snapshot_and_restore_is_protected(
    monkeypatch,
):
    now = 100.0
    monkeypatch.setenv("SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S", "1")
    monkeypatch.setattr("time.monotonic", lambda: now)
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.prime_bootstrap([], [req], cache)
    ticket = ledger._requests[req.cache_request_handle].ticket
    connector.states.clear()
    now += 1.1
    req.restore = True
    ledger.prime_bootstrap([], [req], cache)
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()
    req.restore = False
    ledger.prime_bootstrap([], [req], cache)
    assert ledger.reserved_bytes == 0
    connector.cancel_prefetch.assert_called_once_with(
        _request_key(req.cache_request_handle), ticket=ticket
    )


def test_formal_takeover_removes_early_ttl_without_releasing_credit(monkeypatch):
    now = 100.0
    monkeypatch.setenv("SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S", "1")
    monkeypatch.setattr("time.monotonic", lambda: now)
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.prime_bootstrap([], [req], cache)
    ticket = ledger._requests[req.cache_request_handle].ticket
    now += 1.1
    ledger.refresh_local_ready(cache, [req])
    ledger.prime_bootstrap([req], [], cache)
    ledger.update([req], cache)
    assert req.cache_request_handle not in ledger._early
    assert req.cache_request_handle not in ledger._deadlines
    assert ledger._requests[req.cache_request_handle].ticket == ticket
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()


@pytest.mark.parametrize("missing", [True, False])
def test_missing_or_changed_ticket_clears_estimates_without_cancelling_successor(
    missing,
):
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.update([req], cache)
    rid = _request_key(req.cache_request_handle)
    connector.states[rid]["reusable_end"] = 8
    ledger.update([req], cache)
    assert ledger.ready_prefix_end(req.cache_request_handle) == 8
    if missing:
        connector.states.clear()
    else:
        connector.states[rid]["ticket"] += 1
    ledger.update([req], cache)
    assert ledger.ready_prefix_end(req.cache_request_handle) == 0
    assert req.cache_request_handle not in ledger._states
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()


def test_soft_wait_is_bounded_and_rank_replicated(monkeypatch):
    now = 100.0
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS", "20")
    monkeypatch.setattr("time.monotonic", lambda: now)
    connector = Connector()
    req = request()
    ledger = window()
    connector.queued_prefetch_read_p90 = Mock(return_value=0.01)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(prefill_ttft_throughput=400),
    )
    ledger.update([req], Tree(connector))
    connector.states[_request_key(req.cache_request_handle)].update(
        read_started_at=now, read_complete=True, benefit_tokens=8
    )
    ledger.update([req], Tree(connector))
    assert ledger.admission_should_wait(req.cache_request_handle)
    now += 0.021
    ledger.update([req], Tree(connector))
    assert not ledger.admission_should_wait(req.cache_request_handle)
    follower = Connector()
    follower.is_prefetch_leader = False
    follower.sync_early_prefetch = Mock(return_value=connector.frames[-1])
    follower_window = window()
    follower_window.update([request()], Tree(follower))
    assert not follower_window.admission_should_wait(req.cache_request_handle)
    assert follower.started == []
    assert follower_window.reserved_bytes == ledger.reserved_bytes


def test_partial_result_keeps_lease_credit_until_real_restore_commit():
    connector = Connector()
    req = request()
    cache = Tree(connector)
    ledger = window()
    ledger.update([req], cache)
    connector.states[_request_key(req.cache_request_handle)].update(
        terminal=True, reusable_end=4, spans=((0, 4),)
    )
    ledger.update([req], cache)
    req.restore = True
    ledger.update([], cache, observe=False)
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()
    req.restore = False
    ledger.bootstrap_queue = ()
    ledger.update([], cache, observe=False)
    assert ledger.reserved_bytes == 0


@pytest.mark.parametrize("leader", [False, True])
def test_idle_cleanup_synchronizes_retirement_without_observing(leader):
    connector = Connector()
    connector.is_prefetch_leader = leader
    connector.sync_early_prefetch = Mock(return_value={"entries": {}})
    ledger = window()
    ledger._observe_local = Mock()
    ledger._capacity_retry_in = 4
    ledger.update([], Tree(connector), observe=False)
    connector.sync_early_prefetch.assert_called_once_with({}, retire_only=True)
    ledger._observe_local.assert_not_called()
    assert ledger._capacity_retry_in == 4
    assert connector.started == []


def test_idle_cleanup_preserves_bootstrap_reservation_without_new_query():
    connector = Connector()
    cache = Tree(connector)
    req = request()
    ledger = window()
    ledger.prime_bootstrap([], [req], cache)
    cache.make_early_cpu_prefix_query = Mock(side_effect=AssertionError("unexpected idle query"))
    connector.sync_early_prefetch = Mock(return_value={"entries": {}})
    ledger.update([], cache, observe=False)
    connector.sync_early_prefetch.assert_called_once_with({}, retire_only=True)
    assert ledger.reserved_bytes == 32
    assert len(connector.started) == 1
    connector.cancel_prefetch.assert_not_called()


def test_probe_local_delta_and_formal_publication_are_separate():
    future = Future()
    connector = SimpleNamespace(
        is_prefetch_leader=True,
        submit_cpu_prefix_probe=Mock(return_value=future),
        sync_cpu_prefix_probe=Mock(side_effect=dict),
        release_prepared_cpu_prefix=Mock(),
    )
    probe = FlexKVCpuPrefixProbe(connector, 4, 64, 10)
    req = request()
    make_query = Tree(None).make_early_cpu_prefix_query
    probe.advance([req], make_query, _request_key)
    future.set_result(([8], [None]))
    probe.advance([req], make_query, _request_key)
    rid = _request_key(req.cache_request_handle)
    assert probe.prefix_end(rid, local=True) == 8
    assert probe.prefix_end(rid) is None
    connector.sync_cpu_prefix_probe.assert_not_called()
    probe.order_for_admission([req], lambda: None)
    assert probe.prefix_end(rid) == 8
    assert probe.prefix_end(rid, query_end=4) is None
    connector.submit_cpu_prefix_probe.assert_called_once()


def test_probe_budget_does_not_gate_long_l3_candidates():
    connector = SimpleNamespace(
        is_prefetch_leader=True,
        submit_cpu_prefix_probe=Mock(return_value=Future()),
        release_prepared_cpu_prefix=Mock(),
    )
    probe = FlexKVCpuPrefixProbe(connector, 4, 64, 10)
    req = request(length=128)
    probe.advance([req], Tree(None).make_early_cpu_prefix_query, _request_key)
    connector.submit_cpu_prefix_probe.assert_not_called()
    assert _request_key(req.cache_request_handle) not in probe.attempted


def test_local_ttft_sort_uses_latest_l2_l3_hints_without_rpc(monkeypatch):
    import sglang.srt.managers.schedule_policy as policy_module

    observed = {}
    tree = SimpleNamespace(
        disable=False,
        observed_cpu_prefix_end=lambda req, **_: observed.get(req.rid, 0),
        observed_ready_prefetch_end=lambda req, **_: observed.get(req.rid, 0),
        ready_prefetch_lengths=Mock(
            side_effect=AssertionError("collective in local sort")
        ),
    )
    policy = policy_module.SchedulePolicy(
        "ttft-target",
        tree,
        False,
        False,
        False,
        ttft_target_s=10,
        ttft_throughput=1000,
        ttft_overload_objective="min-total",
    )
    monkeypatch.setattr(
        policy_module,
        "probe_kv_cache",
        lambda req, cache, *, ready_tokens=0: ready_tokens,
    )
    long = request("long", length=32)
    short = request("short", length=8)
    for req in (long, short):
        req.rid = req.cache_request_handle.rid
        req.time_stats = SimpleNamespace(prefill_ttft_arrival_time=None)
        req._compute_max_prefix_len = lambda length: length - 1
    waiting = [long, short]
    policy._sort_by_ttft(waiting, 0, 0, local_prefix_only=True)
    assert waiting == [short, long]
    observed["long"] = 32
    policy._sort_by_ttft(waiting, 0, 0, local_prefix_only=True)
    assert waiting == [long, short]
    assert long.num_matched_prefix_tokens == 32
    tree.ready_prefetch_lengths.assert_not_called()


def test_successor_request_never_inherits_old_ticket_or_rejection():
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    old = request()
    ledger.update([old], cache)
    old_ticket = ledger._requests[old.cache_request_handle].ticket
    successor = request()
    ledger.update([successor], cache)
    new_ticket = ledger._requests[successor.cache_request_handle].ticket
    assert new_ticket != old_ticket
    assert ledger._requests[successor.cache_request_handle].req is successor
    connector.cancel_prefetch.assert_called_once()
    connector.states[_request_key(successor.cache_request_handle)].update(
        ticket=old_ticket, admission_state="capacity_rejected"
    )
    ledger.update([successor], cache)
    assert ledger.reserved_bytes == 32
    assert ledger._capacity_retry_in == 0
    assert len(connector.started) == 2


def test_partial_absolute_prefix_is_charged_and_replicated():
    connector = Connector()
    ledger = window(capacity=32)
    req = request(length=128)
    ledger.update([req], Tree(connector))
    assert len(connector.started[0][1]) == 8
    assert ledger.reserved_bytes == 32
    entry = connector.frames[0]["entries"][_request_key(req.cache_request_handle)]
    assert len(entry["token_ids"]) == entry["tokens"] == 8


@pytest.mark.parametrize("hybrid", [False, True])
def test_local_l1_probe_does_not_split_or_touch_nodes(hybrid):
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
        FlexKVCacheLifecycleMixin,
    )

    req = request(length=8)
    req.positional_embed_overrides = None
    req._compute_max_prefix_len = lambda length: length - 1
    child = SimpleNamespace(
        key=RadixKey(array("q", range(16))),
        value=object(),
        evicted=False,
        children={},
        last_access_time=123,
    )
    children = {child.key.child_key(4): child}
    root = SimpleNamespace(children=children)
    cache = SimpleNamespace(
        root_node=root,
        disable=False,
        page_size=4,
        is_eagle=False,
        has_uncommitted_restore=lambda req: False,
    )
    if hybrid:
        component = SimpleNamespace(
            create_match_validator=lambda **_: lambda node: len(node.key) >= 4
        )
        cache._inner_cache = SimpleNamespace(
            tree_core=SimpleNamespace(root_node=root, components=(component,))
        )
    probe = FlexKVCacheLifecycleMixin.local_prefix_length
    assert probe(cache, req) == 8
    assert len(child.key) == 16
    assert child.last_access_time == 123
    assert root.children == children
    req.origin_input_ids[4] = 999
    assert probe(cache, req) == 4
    assert len(child.key) == 16
    assert child.last_access_time == 123


def test_readonly_prefix_uses_core_bigram_and_real_checkpoint_boundaries():
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
        FlexKVCacheLifecycleMixin,
    )
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    req = request(length=8)
    req.positional_embed_overrides = None
    req._compute_max_prefix_len = lambda length: length - 1
    key, _ = RadixKey(array("q", range(16))).maybe_to_bigram_view(True)
    key = key.page_aligned(4)
    child = SimpleNamespace(key=key, evicted=False, value=object(), children={})
    root = SimpleNamespace(children={key.child_key(4): child})
    component = SimpleNamespace(
        component_type=ComponentType.FULL,
        create_match_validator=lambda **_: lambda node: True,
    )
    core = SimpleNamespace(root_node=root, components=(component,), is_eagle=True)
    cache = SimpleNamespace(
        _inner_cache=SimpleNamespace(tree_core=core),
        root_node=root,
        disable=False,
        page_size=4,
        is_eagle=False,
        has_uncommitted_restore=lambda req: False,
        swa_reprefill_tail_tokens=lambda: 0,
    )
    probe = FlexKVCacheLifecycleMixin.local_prefix_length
    expected, _ = RadixKey(req.origin_input_ids, limit=8).maybe_to_bigram_view(True)
    assert probe(cache, req) == len(expected.page_aligned(4))

    core.is_eagle = False
    child.key = RadixKey(array("q", range(16)))
    root.children = {child.key.child_key(4): child}
    component.component_type = ComponentType.MAMBA
    assert probe(cache, req) == 0
    req.origin_input_ids = array("q", range(17))
    assert probe(cache, req) == 16
    component.component_type = ComponentType.FULL
    cache.swa_reprefill_tail_tokens = lambda: 9
    assert probe(cache, req, ready_tokens=20) == 8
    assert len(child.key) == 16


@pytest.mark.parametrize("args", [(0, 64, 10), (4, 0, 10), (4, 64, 0)])
def test_probe_rejects_invalid_budgets(args):
    with pytest.raises(ValueError):
        FlexKVCpuPrefixProbe(None, *args)


@pytest.mark.parametrize(
    "estimate,started", [(None, False), (0.03, False), (0.01, True)]
)
@pytest.mark.parametrize("early", [False, True])
def test_minimum_load_uses_query_p90_budget(monkeypatch, estimate, started, early):
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_MIN_LOAD_TOKENS", "12")
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_QUERY_BUDGET_MS", "20")
    connector = Connector()
    connector.queued_prefetch_query_p90 = Mock(return_value=estimate)
    req = request()
    cache = Tree(connector)
    ledger = window()
    if early:
        ledger.prime_bootstrap([], [req], cache)
    else:
        ledger.update([req], cache)
    assert bool(connector.started) is started
    if started:
        assert connector.started[0][2]["min_load_tokens"] == 12


def test_minimum_load_uses_remaining_prefix_not_prompt_length(monkeypatch):
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_MIN_LOAD_TOKENS", "8")
    connector = Connector()
    connector.queued_prefetch_query_p90 = Mock(return_value=0.03)
    cache = Tree(connector)
    cache.local_prefix_length = Mock(return_value=4)
    cache.observed_cpu_prefix_end = Mock(return_value=4)
    ledger = window()
    ledger.update([request()], cache)
    assert connector.started == []
    connector.queued_prefetch_query_p90.return_value = 0.01
    req = request()
    ledger.update([req], cache)
    assert len(connector.started) == 1
    cache.observed_cpu_prefix_end.return_value = 8
    ledger = window()
    ledger.update([request()], cache)
    assert len(connector.started) == 1


def test_early_budget_does_not_truncate_but_formal_admission_can():
    connector = Connector()
    cache = Tree(connector)
    req = request(length=128)
    ledger = window(capacity=32)
    ledger.prime_bootstrap([], [req], cache)
    assert connector.started == []
    ledger.update([req], cache)
    assert len(connector.started[0][1]) == 8


@pytest.mark.parametrize(
    "estimate,benefit,read_start,expected",
    [
        (None, 8, 100, False),
        (0.03, 8, 100, False),
        (0.01, 1, 100, False),
        (0.01, 8, 99.98, False),
        (0.01, 8, 100, True),
    ],
)
def test_soft_wait_uses_read_prediction_and_compute_benefit(
    monkeypatch, estimate, benefit, read_start, expected
):
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS", "20")
    monkeypatch.setattr("time.monotonic", lambda: 100.0)
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(prefill_ttft_throughput=400),
    )
    connector = Connector()
    connector.queued_prefetch_read_p90 = Mock(return_value=estimate)
    req = request()
    ledger = window()
    ledger.update([req], Tree(connector))
    connector.states[_request_key(req.cache_request_handle)].update(
        read_started_at=read_start,
        read_complete=True,
        benefit_tokens=benefit,
    )
    ledger.update([req], Tree(connector))
    assert ledger.admission_should_wait(req.cache_request_handle) is expected
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()


@pytest.mark.parametrize("elapsed,expected", [(0.9, True), (0.99, False), (1.1, False)])
def test_soft_wait_respects_request_ttft_deadline(monkeypatch, elapsed, expected):
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
        FlexKVCacheLifecycleMixin,
    )

    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS", "20")
    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_schedule",
        lambda: SimpleNamespace(prefill_ttft_target_s=1.0),
    )
    req = request()
    req.time_stats = SimpleNamespace(prefill_ttft_arrival_time=100)
    cache = SimpleNamespace(
        flexkv_prefetch_window=SimpleNamespace(admission_should_wait=lambda _: True)
    )
    assert (
        FlexKVCacheLifecycleMixin.should_wait_for_prefetch(cache, req, 100 + elapsed)
        is expected
    )


def test_bootstrap_serializes_metadata_but_overlaps_completed_queries_with_reads():
    connector = Connector()
    cache = Tree(connector)
    ledger = window(capacity=1024)
    candidates = [request(str(i)) for i in range(64)]
    ledger.prime_bootstrap([], candidates, cache)
    assert len(connector.started) == 1
    for _ in range(4):
        ledger.prime_bootstrap([], candidates, cache)
    assert len(connector.started) == 1
    connector.states[_request_key(candidates[0].cache_request_handle)][
        "metadata_complete"
    ] = True
    ledger.prime_bootstrap([], candidates, cache)
    assert len(connector.started) == 1
    for count in range(1, 4):
        connector.states[
            _request_key(candidates[count - 1].cache_request_handle)
        ].update(
            metadata_done=True,
            terminal=False,
        )
        ledger.prime_bootstrap([], candidates, cache)
        assert len(connector.started) == count + 1
    connector.states[_request_key(candidates[3].cache_request_handle)][
        "metadata_done"
    ] = True
    ledger.prime_bootstrap([], candidates, cache)
    assert len(connector.started) == 4


def test_zero_lookahead_restores_l2_snapshot_gated_bootstrap(monkeypatch):
    monkeypatch.setenv("SGLANG_FLEXKV_BOOTSTRAP_PREFETCH_LOOKAHEAD", "0")
    connector = Connector()
    cache = Tree(connector)
    cache.observed_cpu_prefix_end = Mock(return_value=None)
    req = request()
    ledger = window()
    ledger.prime_bootstrap([], [req], cache)
    assert connector.started == []
    cache.observed_cpu_prefix_end.return_value = 0
    ledger.prime_bootstrap([], [req], cache)
    assert len(connector.started) == 1
    assert connector.started[0][2]["bootstrap_query"] is False


@pytest.mark.parametrize("kind", ["commands", "query_backlog"])
def test_formal_admission_backlog_blocks_new_bootstrap_and_tokenizer_jobs(kind):
    connector = Connector()
    setattr(
        connector,
        (
            "has_queued_prefetch_commands"
            if kind == "commands"
            else "formal_prefetch_query_backlog"
        ),
        True,
    )
    cache = Tree(connector)
    ledger = window()
    req = request()
    ledger.prime_bootstrap([], [req], cache)
    hint = SimpleNamespace(
        cache_request_handle=CacheRequestHandle("hint", 0),
        prefix=SimpleNamespace(tokens=array("q", range(8))),
    )
    assert ledger.start_tokenizer_jobs([(hint, "hint", 8, None)], connector) == 0
    assert connector.started == []


def test_tokenizer_l3_pressure_limits_count_and_uncached_backlog(monkeypatch):
    monkeypatch.setenv("SGLANG_FLEXKV_TOKENIZER_L3_MAX_WAITING_REQS", "2")
    monkeypatch.setenv("SGLANG_FLEXKV_TOKENIZER_L3_MAX_BACKLOG_TOKENS", "0")
    connector = Connector()
    cache = Tree(connector)
    reqs = [request(str(i)) for i in range(3)]
    ledger = window(capacity=1024)
    ledger.update(reqs, cache)
    assert ledger._formal_waiters
    monkeypatch.setenv("SGLANG_FLEXKV_TOKENIZER_L3_MAX_WAITING_REQS", "0")
    monkeypatch.setenv("SGLANG_FLEXKV_TOKENIZER_L3_MAX_BACKLOG_TOKENS", "20")
    ledger.update(reqs, cache)
    assert ledger._formal_waiters
    cache.observed_cpu_prefix_end = Mock(return_value=8)
    ledger.update(reqs, cache)
    assert not ledger._formal_waiters


@pytest.mark.parametrize("early", [False, True])
def test_full_device_prefix_skips_l3_even_with_zero_min_load(monkeypatch, early):
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_MIN_LOAD_TOKENS", "0")
    connector = Connector()
    cache = Tree(connector)
    cache.local_prefix_length = Mock(return_value=8)
    ledger = window()
    req = request()
    if early:
        ledger.prime_bootstrap([], [req], cache)
    else:
        ledger.update([req], cache)
    assert connector.started == []
    assert ledger.reserved_bytes == 0


def test_bootstrap_known_empty_retires_bytes_and_suppresses_only_until_deadline(
    monkeypatch,
):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    req = request()
    ledger.prime_bootstrap([], [req], cache)
    connector.states[_request_key(req.cache_request_handle)]["terminal"] = True
    ledger.prime_bootstrap([], [req], cache)
    assert ledger.reserved_bytes == 0
    assert len(connector.started) == 1
    ledger.update([req], cache)
    assert len(connector.started) == 1
    now[0] = 31
    ledger.update([req], cache)
    assert len(connector.started) == 2
    assert connector.started[-1][2]["bootstrap_query"] is False


@pytest.mark.parametrize("failure", ["expired", "rejected", "backend_error"])
def test_bootstrap_failure_or_expiry_retries_only_at_formal_admission(
    monkeypatch, failure
):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    req = request()
    ledger.prime_bootstrap([], [req], cache)
    snapshot = connector.states[_request_key(req.cache_request_handle)]
    if failure == "expired":
        now[0] = 31
    elif failure == "rejected":
        snapshot["admission_state"] = "other_rejected"
    else:
        snapshot.update(terminal=True, error="read failed")
    ledger.prime_bootstrap([], [req], cache)
    assert ledger.reserved_bytes == 0
    ledger.prime_bootstrap([], [req], cache)
    assert len(connector.started) == 1
    ledger.update([req], cache)
    assert len(connector.started) == 2
    assert connector.started[-1][2]["bootstrap_query"] is False


@pytest.mark.parametrize("protected", ["partial", "unknown", "reading"])
def test_expired_early_transport_keeps_credit_and_partial_ready_is_local_only(
    monkeypatch, protected
):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    req = request()
    ledger.prime_bootstrap([], [req], cache)
    snapshot = connector.states[_request_key(req.cache_request_handle)]
    if protected == "partial":
        snapshot.update(terminal=True, spans=((0, 8),), reusable_end=0)
    elif protected == "unknown":
        snapshot["admission_state"] = "transport_unknown"
    else:
        snapshot["read_started_at"] = 0.0
    now[0] = 31
    ledger.refresh_local_ready(cache)
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()
    if protected == "partial":
        assert ledger.ready_prefix_end(req.cache_request_handle, local=True) == 8
    ledger.update([req], cache)
    assert ledger.ready_prefix_end(req.cache_request_handle) == 0
    assert connector.frames[-1]["ready"][_request_key(req.cache_request_handle)] == 0
    assert len(connector.started) == 1


@pytest.mark.parametrize("async_enabled", [False, True])
@pytest.mark.parametrize("leader", [False, True])
def test_optional_cpu_peek_unsupported_disables_consistently_but_async_stays_required(
    monkeypatch, async_enabled, leader
):
    from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
        FlexKVCacheLifecycleMixin,
    )

    monkeypatch.setenv("SGLANG_FLEXKV_ASYNC_PREFETCH", str(int(async_enabled)))
    monkeypatch.setenv("SGLANG_FLEXKV_EARLY_CPU_PEEK", "1")
    monkeypatch.setenv("SGLANG_FLEXKV_BYTE_PREFETCH_WINDOW", "0")
    connector = SimpleNamespace(
        is_prefetch_leader=leader,
        supports_cpu_prefix_probe=not leader,
        sync_cpu_prefix_probe=Mock(return_value={"supported": False}),
    )
    cache = FlexKVCacheLifecycleMixin()
    cache.flexkv_connector = connector
    with patch(
        "sglang.srt.runtime_context.get_disagg",
        return_value=SimpleNamespace(disaggregation_mode="prefill"),
    ), patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(pp_size=1, dp_size=1),
    ):
        if async_enabled:
            with pytest.raises(RuntimeError, match="paired SDK"):
                cache._configure_prefetch_window()
        else:
            cache._configure_prefetch_window()
            assert cache.cpu_prefix_probe is None
            assert cache.flexkv_prefetch_window is None
    connector.sync_cpu_prefix_probe.assert_called_once()


def test_expired_cpu_probe_refreshes_once_only_near_queue_head(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    reqs = [request(str(i)) for i in range(3)]
    ids = [_request_key(req.cache_request_handle) for req in reqs]
    future = Future()
    connector = SimpleNamespace(
        is_prefetch_leader=True,
        submit_cpu_prefix_probe=Mock(return_value=future),
        release_prepared_cpu_prefix=Mock(),
    )
    probe = FlexKVCpuPrefixProbe(connector, 1, 64, 1)
    probe.attempted.update(ids)
    probe.observed_at.update(dict.fromkeys(ids, 0.0))
    now[0] = 2
    probe.advance(
        reqs, lambda req, rid: (rid, req.origin_input_ids[:-1], None), _request_key
    )
    submitted = connector.submit_cpu_prefix_probe.call_args.args[0]
    assert [query[0] for query in submitted] == [ids[0]]
    future.set_result(([8], [None]))
    probe.advance(
        reqs, lambda req, rid: (rid, req.origin_input_ids[:-1], None), _request_key
    )
    assert ids[2] not in probe.attempted
    now[0] = 4
    connector.submit_cpu_prefix_probe.reset_mock()
    probe.advance(
        [reqs[0], reqs[2]],
        lambda req, rid: (rid, req.origin_input_ids[:-1], None),
        _request_key,
    )
    submitted = connector.submit_cpu_prefix_probe.call_args.args[0]
    assert [query[0] for query in submitted] == [ids[2]]
    assert ids[0] in probe.attempted
    assert ids[0] in probe.reprobed


@pytest.mark.parametrize("state", ["transport_unknown", "reading"])
def test_missing_snapshot_does_not_forget_active_transport_across_multiple_ttl_polls(
    monkeypatch, state
):
    now = [0.0]
    monkeypatch.setattr("time.monotonic", lambda: now[0])
    connector = Connector()
    cache = Tree(connector)
    ledger = window()
    req = request()
    ledger.prime_bootstrap([], [req], cache)
    snapshot = connector.states[_request_key(req.cache_request_handle)]
    if state == "reading":
        snapshot["read_started_at"] = 0.0
    else:
        snapshot["admission_state"] = state
    ledger.refresh_local_ready(cache)
    connector.states.clear()
    for current in (31, 32, 33):
        now[0] = current
        ledger.refresh_local_ready(cache)
    assert ledger.reserved_bytes == 32
    connector.cancel_prefetch.assert_not_called()
