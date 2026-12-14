"""First-forward allocation, mapped-rank readiness and A layout contracts."""

import threading
from collections import defaultdict
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import zmq

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.bootstrap import (
    BootstrapReady,
    DeferredBootstrap,
    PrefillReady,
)
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.server_args import ServerArgs


def test_start_resolves_optimistic_dependency_without_rewriting_input():
    args = ServerArgs(model_path="dummy", disaggregation_mode="prefill",
                      disaggregation_decode_allocation_policy="prefill_start",
                      tp_size=4, attn_cp_size=4)
    handle_pd_disaggregation(args)
    assert resolving_view(args).optimistic_prefill_attempts == 1
    assert args.optimistic_prefill_attempts == 0


def test_ready_is_once_per_owner_and_arrival_order_independent():
    table = DeferredBootstrap(10)
    manager = SimpleNamespace(deferred_bootstrap=table, _notify_bootstrap=Mock())
    sender = MooncakeKVSender.__new__(MooncakeKVSender)
    sender._owns_bootstrap_room = True
    sender.kv_mgr = manager
    sender.bootstrap_room = 1
    sender._prefill_complete_time = None
    table.open(1, sender)
    table.register(1, ("decode", 1234))
    sender.mark_prefill_started()
    sender.mark_prefill_started()
    manager._notify_bootstrap.assert_called_once_with(
        1, BootstrapReady(("decode", 1234), table.rooms[1])
    )


def test_decode_waits_for_all_mapped_ranks_ignoring_duplicates_and_unknown():
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.defer_decode_allocation = True
    manager.request_status = {1: KVPoll.Bootstrapping}
    manager.prefill_ready_tracker = {1: PrefillReady(frozenset({0, 4, 8, 12}))}
    manager.required_prefill_response_num_table = {1: 4}
    manager.prefill_response_tracker = defaultdict(set)
    manager.update_status = lambda room, status: manager.request_status.__setitem__(room, status)
    for rank in [0, 0, 99, 4, 8]:
        manager.apply_prefill_status(bootstrap_room=1, status=KVPoll.WaitingForInput,
                                     prefill_rank=rank, failure_reason=None)
        assert manager.request_status[1] == KVPoll.Bootstrapping
    manager.apply_prefill_status(bootstrap_room=1, status=KVPoll.WaitingForInput,
                                 prefill_rank=12, failure_reason=None)
    assert manager.request_status[1] == KVPoll.WaitingForInput
    assert not manager.prefill_response_tracker[1]


def test_native_dsv4_state_geometry_supported_but_other_cp_rejected():
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.attn_cp_size = 8
    manager.is_hybrid_mla_backend = False
    manager.is_dsv4_backend = True
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.kv_args = SimpleNamespace(state_types=[StateType.SWA, StateType.SWA_RING,
                                                  StateType.DSV4_REQUEST_STATE])
    memory = SimpleNamespace(enable_hierarchical_cache=True,
                             hicache_storage_backend="flexkv", hicache_write_policy="write_through")
    with patch("sglang.srt.disaggregation.common.conn.get_memory", return_value=memory):
        manager._validate_deferred_layout()
        manager.is_dsv4_backend = False
        manager.is_hybrid_mla_backend = True
        with pytest.raises(ValueError, match="KV pools"):
            manager._validate_deferred_layout()
        manager.kv_args.state_types = []
        with patch("sglang.srt.disaggregation.common.conn.get_parallel",
                   return_value=SimpleNamespace(enable_dsa_cache_layer_split=False)):
            with pytest.raises(ValueError, match="CP requires"):
                manager._validate_deferred_layout()
            manager.attn_cp_size = 1
            with pytest.raises(ValueError, match="HiCache storage"):
                manager._validate_deferred_layout()


def test_notification_helper_only_handles_nonaborted_prefill():
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True),
                            reqs=[SimpleNamespace(disagg_kv_sender=Mock())])
    scheduler = SchedulerDisaggregationPrefillMixin.__new__(SchedulerDisaggregationPrefillMixin)
    with patch("sglang.srt.disaggregation.prefill.get_disagg",
               return_value=SimpleNamespace(disaggregation_decode_allocation_policy="prefill_start")), \
         patch("sglang.srt.disaggregation.prefill.is_aborted", return_value=False):
        scheduler._notify_decode_allocation_after_forward(batch)
        batch.reqs[0].disagg_kv_sender.mark_prefill_started.assert_called_once()
    batch.reqs[0].disagg_kv_sender.reset_mock()
    with patch("sglang.srt.disaggregation.prefill.get_disagg",
               return_value=SimpleNamespace(disaggregation_decode_allocation_policy="prefill_complete")):
        scheduler._notify_decode_allocation_after_forward(batch)
        batch.reqs[0].disagg_kv_sender.mark_prefill_started.assert_not_called()


def _ready_manager():
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.deferred_bootstrap = DeferredBootstrap(10)
    manager.request_status = {}
    manager.failure_lock = threading.Lock()
    manager.failure_records = {}
    manager._prefill_unique_rank = lambda: 0
    manager.bootstrap_timeout = 0.5
    manager._stopped = False
    manager._send_multipart_locked = Mock(
        side_effect=AssertionError("READY must not call the blocking status path")
    )
    return manager


def _ready(manager, room, endpoint):
    owner = object()
    manager.request_status[room] = KVPoll.Bootstrapping
    manager.deferred_bootstrap.open(room, owner)
    manager.deferred_bootstrap.register(room, endpoint)
    return manager.deferred_bootstrap.complete(room, owner), owner


@pytest.mark.parametrize("blocked", ["socket_lock", "backpressure"])
def test_ready_worker_nonblocking_fairness_timeout_and_shutdown(monkeypatch, blocked):
    manager = _ready_manager()
    now = [100.0]
    monkeypatch.setattr(
        "sglang.srt.disaggregation.common.conn.time.monotonic", lambda: now[0]
    )
    fast_sent = threading.Event()
    slow_failed = threading.Event()
    calls = []
    slow_lock = threading.Lock()
    if blocked == "socket_lock":
        slow_lock.acquire()
    manager._socket_send_locks = {
        "tcp://slow:1": slow_lock,
        "tcp://fast:2": threading.Lock(),
    }

    def send(endpoint, parts, flags):
        assert flags == zmq.DONTWAIT
        calls.append((endpoint, parts))
        if endpoint == "tcp://slow:1":
            raise zmq.Again()
        now[0] = 101.0
        fast_sent.set()

    manager._connect = lambda endpoint, **kw: SimpleNamespace(
        send_multipart=lambda parts, flags: send(endpoint, parts, flags)
    )
    original_record = manager.record_failure

    def record(room, reason):
        original_record(room, reason)
        slow_failed.set()

    manager.record_failure = record
    slow, _ = _ready(manager, 1, ("slow", 1))
    fast, _ = _ready(manager, 2, ("fast", 2))
    worker = manager._start_bootstrap_ready_worker()
    try:
        manager._notify_bootstrap(1, slow)
        manager._notify_bootstrap(2, fast)
        assert fast_sent.wait(3)
        assert slow_failed.wait(3)
        assert manager.request_status[1] == KVPoll.Failed
        assert "notification timed out" in manager.failure_records[1]
        assert manager.request_status[2] == KVPoll.Bootstrapping
    finally:
        manager._stopped = True
        worker.join(timeout=3)
        if slow_lock.locked():
            slow_lock.release()
    assert not worker.is_alive()
    assert any(endpoint == "tcp://fast:2" for endpoint, _ in calls)
    manager._send_multipart_locked.assert_not_called()


@pytest.mark.parametrize("replacement", [False, True])
def test_ready_send_and_failure_are_fenced_against_abort_and_room_reuse(replacement):
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager.deferred_bootstrap.fail(1)
    if replacement:
        del manager.deferred_bootstrap.rooms[1]
        _ready(manager, 1, ("decode", 1))
    manager._socket_send_locks = {"tcp://decode:1": threading.Lock()}
    sock = Mock()
    manager._connect = Mock(return_value=sock)
    assert manager._try_send_bootstrap_status(1, ready)
    sock.send_multipart.assert_not_called()
    manager._fail_bootstrap_ready(1, ready, "late failure", notify_peer=True)
    assert manager.request_status[1] == KVPoll.Bootstrapping
    assert manager.failure_records == {}
    sock.send_multipart.assert_not_called()


def test_ready_queue_full_fails_current_room_without_blocking_or_network_io():
    manager = _ready_manager()
    ready, _ = _ready(manager, 1, ("decode", 1))
    manager._bootstrap_ready_queue = Queue(maxsize=1)
    manager._bootstrap_ready_queue.put_nowait((99, ready, 0))
    manager._notify_bootstrap(1, ready)
    assert manager._bootstrap_ready_queue.qsize() == 1
    assert manager.request_status[1] == KVPoll.Failed
    assert manager.failure_records[1] == "Bootstrap ready queue is full"
    manager._send_multipart_locked.assert_not_called()


def test_ready_send_failure_marks_current_room_once_and_does_not_resurrect_success():
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager._fail_bootstrap_ready(1, ready, "network failed")
    manager._fail_bootstrap_ready(1, ready, "late error")
    assert manager.request_status[1] == KVPoll.Failed
    assert manager.failure_records[1] == "network failed"
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager.deferred_bootstrap.close(1, owner, success=True)
    manager.request_status[1] = KVPoll.Success
    manager._fail_bootstrap_ready(1, ready, "late error")
    assert manager.request_status[1] == KVPoll.Success
    assert manager.failure_records == {}


@pytest.mark.parametrize("overlap", [False, True])
def test_real_run_batch_publishes_start_before_cached_prefix_and_forward(overlap):
    from sglang.srt.managers.scheduler import Scheduler

    events = []

    class ForwardBoundary(Exception):
        pass

    sender = SimpleNamespace(mark_prefill_started=lambda: events.append("ready"))
    req = SimpleNamespace(disagg_kv_sender=sender, finished_reason=None, to_finish=None)
    batch = SimpleNamespace(
        reqs=[req],
        extend_num_tokens=0,
        forward_mode=SimpleNamespace(
            is_extend=lambda: True,
            is_split_prefill=lambda: False,
            is_prebuilt=lambda: False,
        ),
    )
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.metrics_reporter = Mock()
    scheduler.scheduler_stage_metrics = None
    scheduler.forward_ct = 0
    scheduler._sched_idled = False
    scheduler.scripted_scheduler_hook = None
    scheduler.profiler_manager = Mock()
    scheduler.forward_sleep_time = None
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.enable_overlap = overlap

    def boundary(batch):
        events.append("cached_prefix")
        raise ForwardBoundary()

    scheduler.early_send_fence_for_batch = boundary
    with patch(
        "sglang.srt.disaggregation.prefill.get_disagg",
        return_value=SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_start"
        ),
    ):
        assert events == []
        with pytest.raises(ForwardBoundary):
            scheduler.run_batch(batch)
    assert events == ["ready", "cached_prefix"]
    assert batch.forward_iter == 1


@pytest.mark.parametrize("tp_size", [1, 2])
def test_real_route_receiver_init_joins_all_cp_tp_ready_ranks(tp_size):
    import asyncio
    import json
    from sglang.srt.disaggregation.common.conn import (
        CommonKVBootstrapServer,
        PrefillRankInfo,
        PrefillServerInfo,
    )
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVReceiver

    table = {
        0: {
            cp: {
                tp: {0: PrefillRankInfo("prefill", 100 + cp * tp_size + tp)}
                for tp in range(tp_size)
            }
            for cp in range(4)
        }
    }
    server = SimpleNamespace(
        _is_ready=lambda: True, lock=asyncio.Lock(), prefill_port_table=table
    )
    manager = _ready_manager()
    manager.deferred_bootstrap = None
    manager.defer_decode_allocation = True
    manager._active_room_owners = {}
    manager.addr_to_rooms_tracker = defaultdict(set)
    manager.connection_lock = threading.Lock()
    manager.connection_pool = {}
    manager.is_mla_backend = True
    manager.is_hybrid_mla_backend = False
    manager.is_dsv4_backend = True
    manager.enable_staging = False
    manager.local_ip, manager.rank_port = "decode", 999
    manager.required_prefill_response_num_table = {}
    manager.prefill_response_tracker = defaultdict(set)
    manager._staging_outstanding = {}
    manager.record_failure = Mock()
    manager.update_status = lambda room, status: manager.request_status.__setitem__(
        room, status
    )
    manager.check_status = lambda room: manager.request_status[room]
    manager.waiting_timeout = 5
    manager.get_session_id = Mock(return_value="decode-session")
    manager.prefill_info_table = {
        "prefill:8998": PrefillServerInfo(
            attn_tp_size=tp_size,
            attn_cp_size=4,
            dp_size=1,
            pp_size=1,
            page_size=4,
            kv_cache_dtype=None,
            follow_bootstrap_room=True,
            decode_allocation_policy="prefill_start",
            target_tp_rank=0,
            target_tp_ranks=list(range(tp_size)),
            target_cp_ranks=list(range(4)),
            target_pp_ranks=[0],
            required_dst_info_num=1,
            required_prefill_response_num=4 * tp_size,
        )
    }
    receiver = MooncakeKVReceiver(manager, "prefill:8998", 1)
    receiver._register_kv_args = Mock(return_value=True)
    receiver._connect_to_bootstrap_server = Mock(
        return_value=(Mock(), threading.Lock())
    )

    def route(url, **kwargs):
        from urllib.parse import parse_qs, urlparse

        params = {
            key: values[0] for key, values in parse_qs(urlparse(url).query).items()
        }
        response = asyncio.run(
            CommonKVBootstrapServer._handle_route_get(
                server, SimpleNamespace(query=params)
            )
        )
        assert response.status == 200
        payload = json.loads(response.text)
        assert "cp_rank" not in payload and "tp_rank" not in payload
        return SimpleNamespace(status_code=200, json=lambda: payload, headers={})

    with patch(
        "sglang.srt.disaggregation.common.conn._get_bootstrap_session",
        return_value=SimpleNamespace(get=route),
    ), patch(
        "sglang.srt.disaggregation.common.conn.get_disagg",
        return_value=SimpleNamespace(
            disaggregation_decode_allocation_policy="prefill_start"
        ),
    ):
        receiver.init(0)
    if tp_size != 1:
        assert manager.request_status[1] == KVPoll.Failed
        manager.record_failure.assert_called_once()
        assert "TP1/PP1" in manager.record_failure.call_args.args[1]
        assert 1 not in getattr(manager, "prefill_ready_tracker", {})
        receiver._register_kv_args.assert_not_called()
        return
    manager.record_failure.assert_not_called()
    expected = set(range(4 * tp_size))
    assert manager.prefill_ready_tracker[1].expected_ranks == expected
    for rank in [0, 0, 999, *sorted(expected - {0})[:-1]]:
        manager.apply_prefill_status(
            bootstrap_room=1, status=KVPoll.WaitingForInput, prefill_rank=rank
        )
        assert manager.request_status[1] == KVPoll.Bootstrapping
    manager.apply_prefill_status(
        bootstrap_room=1, status=KVPoll.WaitingForInput, prefill_rank=max(expected)
    )
    assert manager.request_status[1] == KVPoll.WaitingForInput
    assert len(receiver.bootstrap_infos) == 4 * tp_size


@pytest.mark.parametrize("empty", [False, True])
def test_waiting_probe_advances_before_bootstrap_and_empty_queue_guard(empty):
    req = SimpleNamespace(pending_bootstrap=False, finished_reason=None, to_finish=None)
    events = []
    cache = SimpleNamespace(
        cpu_prefix_probe=object(),
        advance_cpu_prefix_probe=lambda queue: events.append(list(queue)),
    )
    scheduler = SchedulerDisaggregationPrefillMixin.__new__(
        SchedulerDisaggregationPrefillMixin
    )
    scheduler.tree_cache = cache
    scheduler.scheduler_stage_metrics = None
    scheduler.waiting_queue = [] if empty else [req]
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
    scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = object()
    req.disagg_kv_sender = Mock()
    with patch(
        "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
        side_effect=lambda senders, *groups: [KVPoll.Bootstrapping] * len(senders),
    ):
        scheduler.resolve_waiting_queue_bootstrap()
    assert events == [[] if empty else [req]]


@pytest.mark.parametrize("policy", ["prefill_start", "prefill_complete"])
def test_deferred_decode_rejects_dcp_or_decode_cp(policy):
    for geometry in ({"dcp_size": 2}, {"attn_cp_size": 2, "tp_size": 2}):
        args = ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_allocation_policy=policy,
            **geometry
        )
        with pytest.raises(ValueError, match="context parallelism"):
            handle_pd_disaggregation(args)


@pytest.mark.parametrize("policy", ["prefill_start", "prefill_complete"])
def test_final_resolved_optimistic_disable_rejects_both_deferred_policies(policy):
    from sglang.srt.arg_groups.serving_hook import handle_other_validations

    args = ServerArgs(
        model_path="dummy",
        disaggregation_mode="prefill",
        disaggregation_decode_allocation_policy=policy,
        enable_hierarchical_cache=True,
        hicache_storage_backend="flexkv",
        hicache_write_policy="write_back",
    )
    handle_pd_disaggregation(args)
    assert resolving_view(args).optimistic_prefill_attempts == 1
    with pytest.raises(ValueError, match=policy):
        handle_other_validations(args)


def test_terminal_status_send_failure_converges_and_retains_bounded_tombstone():
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager._send_multipart_locked = Mock(side_effect=[zmq.Again(), None])
    assert not manager.send_kv_status_message(
        targets=[("decode", 1)], bootstrap_room=1, status=KVPoll.WaitingForInput
    )
    assert manager.request_status[1] == KVPoll.Failed
    assert manager.deferred_bootstrap.rooms[1].failed
    assert manager._send_multipart_locked.call_count == 2
    manager.deferred_bootstrap.close(1, owner)
    assert manager.deferred_bootstrap.rooms[1].owner is None
    assert manager.deferred_bootstrap.rooms[1].expires_at > 0
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager.deferred_bootstrap.close(1, owner, success=True)
    manager.request_status.pop(1)
    manager._send_multipart_locked = Mock(side_effect=zmq.Again())
    assert not manager.send_kv_status_message(
        targets=[("decode", 1)], bootstrap_room=1, status=KVPoll.Success, _retired=True
    )
    tombstone = manager.deferred_bootstrap.rooms[1]
    assert tombstone.failed and tombstone.owner is None and tombstone.expires_at > 0
    assert manager.failure_records == {} and manager.request_status == {}
    assert manager._send_multipart_locked.call_count == 2


def test_retired_success_send_failure_does_not_fail_reused_room():
    manager = _ready_manager()
    ready, owner = _ready(manager, 1, ("decode", 1))
    manager.deferred_bootstrap.close(1, owner, success=True)
    successor, _ = _ready(manager, 1, ("decode", 1))
    manager._send_multipart_locked = Mock(side_effect=zmq.Again())
    assert not manager.send_kv_status_message(
        targets=[("decode", 1)], bootstrap_room=1, status=KVPoll.Success, _retired=True
    )
    assert manager.deferred_bootstrap.rooms[1] is successor.state
    assert not successor.state.failed
    assert manager.request_status[1] == KVPoll.Bootstrapping
    assert manager.failure_records == {}
    assert manager._send_multipart_locked.call_count == 1
