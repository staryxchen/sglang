"""CPU regressions for room ownership, independent of transport status tables."""

import importlib
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.bootstrap import DeferredBootstrap
from sglang.srt.disaggregation.common.conn import (
    AckTarget,
    KVTransferError,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.decode import DecodeTransferQueue
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

ROOM = 107
ADDR = "prefill:8998"


@pytest.fixture(
    params=[
        ("mooncake", "early"),
        ("mooncake", "prefill_complete"),
        ("nixl", "early"),
        ("mori", "early"),
    ],
    ids=["mooncake-early", "mooncake-deferred", "nixl-early", "mori-early"],
)
def lifecycle(request):
    backend, policy = request.param
    if backend == "mori":
        pytest.importorskip("mori")
    module = importlib.import_module(f"sglang.srt.disaggregation.{backend}.conn")
    prefix = {"mooncake": "Mooncake", "nixl": "Nixl", "mori": "Mori"}[backend]
    with published_topology(disaggregation_decode_allocation_policy=policy):
        yield SimpleNamespace(
            backend=backend,
            policy=policy,
            manager=getattr(module, prefix + "KVManager"),
            sender=getattr(module, prefix + "KVSender"),
            receiver=getattr(module, prefix + "KVReceiver"),
        )


def _manager(lifecycle, *, prefill):
    mgr = lifecycle.manager.__new__(lifecycle.manager)
    mgr.request_status = {}
    mgr._active_room_owners = {}
    mgr.failure_records = {}
    mgr.failure_lock = threading.Lock()
    mgr.defer_decode_allocation = lifecycle.policy == "prefill_complete"
    mgr.deferred_bootstrap = (
        DeferredBootstrap(30) if prefill and mgr.defer_decode_allocation else None
    )
    mgr.req_to_decode_prefix_len = {}
    mgr.transfer_infos = {}
    mgr._staging_outstanding = {}
    mgr._deferred_ack_targets = {}
    mgr._deferred_ack_poisoned_rooms = set()
    mgr._deferred_abort_ack_tracker = {}
    mgr._deferred_abort_generation = 0
    mgr._abort_ack_lock = threading.Lock()
    mgr.enable_deferred_decode_kv_release = True
    mgr.enable_trace = False
    mgr.enable_staging = False
    mgr._staging_ctx = None
    mgr.is_dummy_cp_rank = False
    mgr.enable_all_cp_ranks_for_transfer = False
    mgr.bootstrap_timeout = mgr.waiting_timeout = 30
    mgr.local_ip, mgr.rank_port = "decode", 2
    mgr.addr_to_rooms_tracker = defaultdict(set)
    mgr.required_prefill_response_num_table = {}
    mgr.prefill_response_tracker = defaultdict(set)
    mgr.transfer_statuses = {}
    mgr.exceptions = {}
    mgr._send_abort_ack = Mock()
    mgr._send_multipart_locked = Mock()
    mgr.add_transfer_request = Mock()
    mgr.get_session_id = Mock(return_value="decode-session")
    mgr.prefill_info_table = {
        ADDR: PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=1,
            kv_cache_dtype=None,
            follow_bootstrap_room=True,
            decode_allocation_policy=lifecycle.policy,
            target_tp_rank=0,
            target_tp_ranks=[0],
            target_cp_ranks=[0],
            target_pp_ranks=[0],
            required_dst_info_num=1,
            required_prefill_response_num=1,
        )
    }
    return mgr


def _receiver(lifecycle, mgr):
    receiver = lifecycle.receiver(mgr, ADDR, ROOM)
    receiver.bootstrap_infos = [
        {"rank_ip": "prefill", "rank_port": 1, "is_dummy": False}
    ]
    receiver._socket = Mock()
    receiver._connect_to_bootstrap_server = Mock(
        return_value=(receiver._socket, threading.Lock())
    )
    with patch.object(receiver, "_setup_bootstrap_infos"):
        receiver.init(0)
    return receiver


def test_sender_duplicate_cannot_mutate_incumbent(lifecycle):
    mgr = _manager(lifecycle, prefill=True)
    metadata = {"peer": object()}
    # Decode metadata can legitimately precede the first local sender.
    mgr.request_status[ROOM] = KVPoll.WaitingForInput
    mgr.transfer_infos[ROOM] = metadata
    mgr.req_to_decode_prefix_len[ROOM] = 8
    incumbent = lifecycle.sender(mgr, ADDR, ROOM)
    incumbent.init(2, 3)
    assert incumbent.poll() == KVPoll.WaitingForInput
    mgr.failure_records[ROOM] = "incumbent diagnostic"

    duplicate = lifecycle.sender(mgr, ADDR, ROOM)
    duplicate.init(99, 99)
    duplicate.mark_prefill_complete()
    assert duplicate.pop_decode_prefix_len() == 0
    duplicate.send(np.array([7], dtype=np.int32))
    duplicate.clear()
    duplicate.abort()
    assert duplicate.poll() == KVPoll.Failed
    with pytest.raises(KVTransferError, match="Duplicate prefill") as exc:
        duplicate.failure_exception()
    assert not exc.value.is_from_another_rank
    assert mgr._active_room_owners[ROOM] is incumbent
    assert mgr.transfer_infos[ROOM] is metadata
    assert mgr.req_to_decode_prefix_len[ROOM] == 8
    assert mgr.failure_records[ROOM] == "incumbent diagnostic"
    assert incumbent.poll() == KVPoll.WaitingForInput
    mgr.add_transfer_request.assert_not_called()
    if mgr.deferred_bootstrap is not None:
        state = mgr.deferred_bootstrap.rooms[ROOM]
        assert state.owner is incumbent
        assert not state.failed and not state.ready


def test_receiver_duplicate_cannot_mutate_incumbent(lifecycle):
    mgr = _manager(lifecycle, prefill=False)
    incumbent = _receiver(lifecycle, mgr)
    expected = incumbent.poll()
    responses = {4}
    mgr.prefill_response_tracker[ROOM] = responses
    mgr.failure_records[ROOM] = "incumbent diagnostic"
    duplicate = _receiver(lifecycle, mgr)
    duplicate.abort()
    duplicate.ensure_abort_notified(force_arm=True)
    duplicate.send_metadata(np.array([9], dtype=np.int32), 3)
    duplicate.clear()
    assert duplicate.poll() == KVPoll.Failed
    with pytest.raises(KVTransferError, match="Duplicate decode") as exc:
        duplicate.failure_exception()
    assert not exc.value.is_from_another_rank
    assert mgr._active_room_owners[ROOM] is incumbent
    assert mgr.failure_records[ROOM] == "incumbent diagnostic"
    assert mgr.prefill_response_tracker[ROOM] is responses
    assert mgr.required_prefill_response_num_table[ROOM] == 1
    assert mgr.addr_to_rooms_tracker[ADDR] == {ROOM}
    assert incumbent.poll() == expected
    assert not mgr._deferred_abort_ack_tracker
    duplicate._socket.send_multipart.assert_not_called()


def test_retired_sender_cannot_touch_reopened_room(lifecycle):
    mgr = _manager(lifecycle, prefill=True)
    old = lifecycle.sender(mgr, ADDR, ROOM)
    mgr.update_status(ROOM, KVPoll.Success)
    assert old.poll() == KVPoll.Success
    old.clear()
    assert not old._owns_bootstrap_room
    assert ROOM not in mgr.request_status
    assert ROOM not in mgr._active_room_owners

    current = lifecycle.sender(mgr, ADDR, ROOM)
    metadata = {"peer": object()}
    mgr.transfer_infos[ROOM] = metadata
    mgr.req_to_decode_prefix_len[ROOM] = 11
    mgr.failure_records[ROOM] = "new sender diagnostic"
    old.clear()
    old.abort()
    old.init(1, 9)
    old.send(np.array([5], dtype=np.int32))
    old.mark_prefill_complete()
    assert old.pop_decode_prefix_len() == 0
    with pytest.raises(KVTransferError):
        old.failure_exception()
    assert mgr._active_room_owners[ROOM] is current
    assert mgr.transfer_infos[ROOM] is metadata
    assert mgr.req_to_decode_prefix_len[ROOM] == 11
    assert mgr.failure_records[ROOM] == "new sender diagnostic"
    assert current.poll() == KVPoll.Bootstrapping
    mgr.add_transfer_request.assert_not_called()


def test_retired_receiver_cannot_touch_reopened_room(lifecycle):
    mgr = _manager(lifecycle, prefill=False)
    old = _receiver(lifecycle, mgr)
    mgr.update_status(ROOM, KVPoll.Success)
    assert old.poll() == KVPoll.Success
    old.clear()
    assert not old._owns_bootstrap_room
    assert ROOM not in mgr.request_status
    assert ROOM not in mgr._active_room_owners

    current = _receiver(lifecycle, mgr)
    expected = current.poll()
    mgr.failure_records[ROOM] = "new receiver diagnostic"
    mgr.transfer_statuses[ROOM] = object()
    old._socket.reset_mock()
    old.clear()
    old.abort()
    old.init(0)
    old.ensure_abort_notified(force_arm=True)
    old.send_metadata(np.array([5], dtype=np.int32), 3)
    mgr._fail_prefill_recompute(old, "stale HTTP error")
    with pytest.raises(KVTransferError):
        old.failure_exception()
    assert mgr._active_room_owners[ROOM] is current
    assert mgr.failure_records[ROOM] == "new receiver diagnostic"
    assert ROOM in mgr.transfer_statuses
    assert mgr.required_prefill_response_num_table[ROOM] == 1
    assert mgr.addr_to_rooms_tracker[ADDR] == {ROOM}
    assert current.poll() == expected
    old._socket.send_multipart.assert_not_called()


@pytest.mark.parametrize("prefill", [True, False], ids=["sender", "receiver"])
def test_missing_status_is_local_terminal_failure(lifecycle, prefill):
    mgr = _manager(lifecycle, prefill=prefill)
    owner = (
        lifecycle.sender(mgr, ADDR, ROOM)
        if prefill
        else _receiver(lifecycle, mgr)
    )
    mgr.request_status.pop(ROOM)
    assert owner.poll() == KVPoll.Failed
    assert owner.conclude_state == KVPoll.Failed
    assert ROOM not in mgr.failure_records
    with pytest.raises(KVTransferError) as exc:
        owner.failure_exception()
    assert not exc.value.is_from_another_rank
    assert ROOM not in mgr._active_room_owners
    assert ROOM not in mgr.request_status


def test_receiver_clear_serializes_with_recompute_failure(lifecycle):
    mgr = _manager(lifecycle, prefill=False)
    receiver = _receiver(lifecycle, mgr)
    error_started = threading.Event()
    finish_error = threading.Event()
    retirement_started = threading.Event()
    record_failure = mgr.record_failure

    def delayed_failure(room, reason):
        error_started.set()
        if not finish_error.wait(timeout=5):
            raise TimeoutError("test did not release the error callback")
        record_failure(room, reason)

    def retire():
        retirement_started.set()
        receiver.clear()

    mgr.record_failure = delayed_failure
    with ThreadPoolExecutor(max_workers=2) as executor:
        error = executor.submit(mgr._fail_prefill_recompute, receiver, "HTTP error")
        try:
            assert error_started.wait(timeout=5)
            retirement = executor.submit(retire)
            assert retirement_started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                retirement.result(timeout=0.05)
        finally:
            finish_error.set()
        error.result(timeout=5)
        retirement.result(timeout=5)
    assert not receiver._owns_bootstrap_room
    assert receiver._local_failure_reason == "HTTP error"
    assert ROOM not in mgr.failure_records


def test_sender_abort_cleanup_retains_drain_ack_target(lifecycle):
    mgr = _manager(lifecycle, prefill=True)
    sender = lifecycle.sender(mgr, ADDR, ROOM)
    target = AckTarget("decode", 2, 5)
    mgr.register_deferred_ack_target(ROOM, target)
    mgr._staging_outstanding[ROOM] = 1
    sender.abort()
    with pytest.raises(KVTransferError, match="Aborted by AbortReq"):
        sender.failure_exception()
    assert ROOM not in mgr.request_status
    assert ROOM not in mgr.failure_records
    assert ROOM not in mgr._active_room_owners
    assert mgr._deferred_ack_targets[ROOM] == {(target.ip, target.port): target}
    mgr._send_abort_ack.assert_not_called()
    mgr._staging_outstanding[ROOM] = 0
    mgr._maybe_ack_drained_abort(ROOM)
    mgr._send_abort_ack.assert_called_once_with(ROOM, target)


def test_deferred_cancellation_before_sender_is_still_terminal(lifecycle):
    if lifecycle.policy != "prefill_complete":
        pytest.skip("Deferred bootstrap cancellation policy")
    mgr = _manager(lifecycle, prefill=True)
    mgr.deferred_bootstrap.fail(ROOM)
    sender = lifecycle.sender(mgr, ADDR, ROOM)
    assert sender.poll() == KVPoll.Failed
    assert mgr._active_room_owners[ROOM] is sender
    with pytest.raises(KVTransferError, match="Cancelled bootstrap room"):
        sender.failure_exception()
    assert ROOM not in mgr._active_room_owners
    assert mgr.deferred_bootstrap.rooms[ROOM].failed
    assert mgr.deferred_bootstrap.rooms[ROOM].owner is None


def test_prefill_admitted_sender_survives_duplicate_left_in_bootstrap_queue(lifecycle):
    mgr = _manager(lifecycle, prefill=True)
    queue = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
    queue.kv_manager = mgr
    queue.transfer_backend = TransferBackend(lifecycle.backend)
    queue.bootstrap_port = 8998
    queue.max_total_num_tokens = 100
    queue.queue = []
    queue.pp_size = 1
    queue.scheduler_stage_metrics = None
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
        available_size=lambda: 8, alloc=lambda: 3
    )
    failures = []

    def bootstrap_failure(req):
        with pytest.raises(KVTransferError, match="Duplicate prefill"):
            req.disagg_kv_sender.failure_exception()
        failures.append(req)

    queue.scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(),
        attn_cp_cpu_group=None,
        attn_tp_cpu_group=None,
        processed_tokens_counter=0,
        token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
        handle_bootstrap_failure=bootstrap_failure,
    )
    first, second = [
        Req(
            rid,
            "",
            [1, 2],
            SamplingParams(),
            bootstrap_host="prefill",
            bootstrap_room=ROOM,
        )
        for rid in ("admitted-A", "waiting-B")
    ]
    with patch(
        "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
        side_effect=lambda senders, *args: [sender.poll() for sender in senders],
    ):
        queue.add(first, 1)
        mgr.update_status(ROOM, KVPoll.WaitingForInput)
        assert queue.pop_bootstrapped() == [first]
        assert not first.pending_bootstrap
        assert queue.queue == []
        queue.add(second, 1)
        assert queue.queue == [second]
        assert second.pending_bootstrap
        assert first.disagg_kv_sender.poll() == KVPoll.WaitingForInput
        mgr.update_status(ROOM, KVPoll.Success)
        assert first.disagg_kv_sender.poll() == KVPoll.Success
        first.disagg_kv_sender.clear()
        # In the original lifecycle B now indexed A's removed status entry.
        assert queue.pop_bootstrapped() == []
    assert failures == [second]
    assert queue.queue == []
    assert ROOM not in mgr.request_status
    assert ROOM not in mgr._active_room_owners


@pytest.mark.parametrize("init_time", [None, 1.0], ids=["partial-publish", "published"])
def test_failed_transfer_holds_pages_until_all_prefill_ranks_drain(lifecycle, init_time):
    """A backend failure must not retire the receiver before arming drain ACKs."""
    mgr = _manager(lifecycle, prefill=False)
    receiver = _receiver(lifecycle, mgr)
    receiver.init_time = init_time
    receiver.bootstrap_infos.append(
        {"rank_ip": "prefill", "rank_port": 3, "is_dummy": False}
    )
    mgr.record_failure(ROOM, "transport failure")
    mgr.update_status(ROOM, KVPoll.Failed)
    entry = SimpleNamespace(
        req=SimpleNamespace(
            rid="failed-transfer",
            bootstrap_room=ROOM,
            return_logprob=False,
            finished_reason=None,
        ),
        kv_receiver=receiver,
        metadata_buffer_index=0,
        hicache_restore_status=None,
        host_staged=False,
    )
    released, freed = [], []
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.queue = [entry]
    queue._deferred_releases = []
    queue.deferred_kv_release_timeout = 30
    queue.enable_host_receive = queue.enable_staging = False
    queue.enable_deferred_kv_release = True
    queue.tp_rank = 0
    queue.metadata_buffers = SimpleNamespace(bootstrap_room=[ROOM])
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(free=freed.append)
    queue.scheduler = SimpleNamespace(
        enable_decode_hicache=False,
        enable_hisparse=False,
        metrics_reporter=SimpleNamespace(enable_metrics=False),
        output_streamer=SimpleNamespace(stream_output=lambda *args: None),
    )
    queue._poll_with_metadata_gate = lambda: [receiver.poll()]
    queue._clean_hicache_prefetch_resources = lambda req: None
    queue._release_request = released.append

    assert queue.pop_transferred() == []
    assert queue.queue == []
    assert released == [] and freed == []
    assert queue.num_pending_deferred_releases() == 1
    generation = receiver._abort_generation
    assert generation is not None
    mgr.note_abort_ack(ROOM, 0, generation)
    queue.resolve_deferred_releases()
    assert released == [] and freed == []
    mgr.note_abort_ack(ROOM, 1, generation)
    queue.resolve_deferred_releases()
    assert released == [entry] and freed == [0]
    assert queue.num_pending_deferred_releases() == 0
    assert ROOM not in mgr._deferred_abort_ack_tracker
