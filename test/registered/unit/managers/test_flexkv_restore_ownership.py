"""Exercise the real scheduling methods without loading the GPU serving stack."""

import ast
import json
import sys
from enum import Enum, auto
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    CacheRequestOutcome,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _tracking_key(rid, attempt=0):
    return json.dumps([rid, attempt], separators=(",", ":"))


def _load_method(filename, class_name, method_name, namespace):
    # Execute the complete production method, not a copy of the guard logic.
    path = Path(__file__).resolve().parents[4] / "python/sglang/srt/managers" / filename
    tree = ast.parse(path.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[method_name]


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_async_metadata_queue_requires_overlap_and_feature_flag(
    overlap, enabled, monkeypatch
):
    queue = object()
    module = ModuleType("sglang.srt.disaggregation.async_kv_metadata")
    module.DeferredKVSendQueue = Mock(return_value=queue)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_init_disagg_prefill_metadata_queue",
        {"envs": envs},
    )
    scheduler = SimpleNamespace(
        enable_overlap=overlap, disagg_prefill_metadata_queue=object()
    )
    with envs.SGLANG_DISAGG_ASYNC_KV_METADATA.override(enabled):
        run(scheduler)
    if overlap and enabled:
        assert scheduler.disagg_prefill_metadata_queue is queue
        module.DeferredKVSendQueue.assert_called_once_with()
    else:
        assert scheduler.disagg_prefill_metadata_queue is None
        module.DeferredKVSendQueue.assert_not_called()


@pytest.mark.parametrize(
    "metadata,fail_cancel", [(False, False), (True, False), (True, True)]
)
def test_abort_waits_for_metadata_snapshot_before_releasing_cache(
    metadata, fail_cancel
):
    order = []

    def cancel(req):
        order.append("cancel")
        if fail_cancel:
            raise RuntimeError("snapshot wait failed")
        order.append("snapshot_done")

    req = SimpleNamespace(
        cache_request_handle=CacheRequestHandle("metadata-abort", 0),
        release_mm_inputs_on_abort=Mock(side_effect=lambda: order.append("mm_release")),
        session=SimpleNamespace(
            streaming=True,
            abort_req=Mock(side_effect=lambda: order.append("session_abort")),
        ),
    )
    finish = Mock(side_effect=lambda *_: order.append("cache_abort"))
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(finish=finish),
        disagg_prefill_metadata_queue=(
            SimpleNamespace(cancel=Mock(side_effect=cancel)) if metadata else None
        ),
    )
    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_release_aborted_request",
        {"CacheRequestOutcome": CacheRequestOutcome},
    )
    if fail_cancel:
        with pytest.raises(RuntimeError, match="snapshot wait failed"):
            run(scheduler, req)
        assert order == ["cancel"]
        finish.assert_not_called()
        req.release_mm_inputs_on_abort.assert_not_called()
        req.session.abort_req.assert_not_called()
    else:
        run(scheduler, req)
        expected = ["mm_release", "cache_abort", "session_abort"]
        if metadata:
            expected = ["cancel", "snapshot_done"] + expected
        assert order == expected
        finish.assert_called_once_with(
            req.cache_request_handle, CacheRequestOutcome.ABORT
        )
    if metadata:
        scheduler.disagg_prefill_metadata_queue.cancel.assert_called_once_with(req)


@pytest.mark.parametrize(
    "waiting,restoring,overlap,expected",
    [
        (3, True, True, (128, 32)),
        (3, True, False, (128, 12)),
        (0, True, True, (0, 32)),
        (0, False, True, None),
        (3, False, True, (128, 32)),
        (3, False, False, None),
        (9, True, True, (128, 36)),
    ],
)
def test_cpu_owned_restore_reserve_uses_only_rank_replicated_waiting_queue(
    waiting, restoring, overlap, expected
):
    class DisaggregationMode(Enum):
        PREFILL = auto()

    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_reserve_flexkv_restore_pages",
        {"DisaggregationMode": DisaggregationMode},
    )
    calls = []
    for inbox_count, bootstrap_count in [(0, 0), (37, 43)]:
        inbox = SimpleNamespace(pending_count=Mock(return_value=inbox_count))
        reserve = Mock()
        scheduler = SimpleNamespace(
            _flexkv_restore_reserve=(128, 64),
            _flexkv_cpu_owned_pages=object(),
            waiting_queue=[object()] * waiting,
            flexkv_tokenizer_inbox=inbox,
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                queue=[object()] * bootstrap_count
            ),
            tree_cache=SimpleNamespace(
                has_uncommitted_restore=lambda _: restoring,
                reserve_restore_pages=reserve,
            ),
            enable_overlap=overlap,
            disaggregation_mode=DisaggregationMode.PREFILL,
            page_size=4,
        )
        run(scheduler, SimpleNamespace(reqs=[object()]))
        inbox.pending_count.assert_not_called()
        calls.append(reserve.call_args_list)
        if expected is None:
            reserve.assert_not_called()
        else:
            reserve.assert_called_once_with(*expected)
    assert calls[0] == calls[1]


def test_non_owned_restore_reserve_retains_full_and_swa_budget():
    reserve = Mock()
    run = _load_method("scheduler.py", "Scheduler", "_reserve_flexkv_restore_pages", {})
    scheduler = SimpleNamespace(
        _flexkv_restore_reserve=(128, 64),
        _flexkv_cpu_owned_pages=None,
        tree_cache=SimpleNamespace(reserve_restore_pages=reserve),
    )
    run(scheduler, SimpleNamespace(reqs=[]))
    reserve.assert_called_once_with(128, 64)


@pytest.mark.parametrize(
    "requested,capable", [(False, False), (True, False), (True, True)]
)
def test_restore_init_binds_forward_stream_even_without_owned_activation(
    requested, capable, monkeypatch
):
    import os

    for key in (
        "FLEXKV_L2_CPU_OWNED_PAGES",
        "FLEXKV_L2_CPU_PAGE_ALLOC",
        "FLEXKV_L2_PROFILE",
        "FLEXKV_RESTORE_PAGE_RESERVE_TOKENS",
        "FLEXKV_RESTORE_SWA_RESERVE_TOKENS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES", "0")
    monkeypatch.setenv("FLEXKV_L2_CPU_OWNED_PAGES", "1" if requested else "0")
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    stream, owner, allocator = object(), object(), object()
    bind = Mock()
    enable = Mock(return_value=allocator if capable else None)
    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_init_flexkv_cpu_restore_pages",
        {
            "os": os,
            "envs": envs,
            "get_disagg": lambda: SimpleNamespace(disaggregation_mode="prefill"),
            "get_parallel": lambda: SimpleNamespace(pp_size=1),
            "current_platform": SimpleNamespace(is_cuda=lambda: False),
        },
    )
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(
            set_restore_forward_stream=bind,
            enable_cpu_restore_pages=enable,
            _cpu_owned_pages=owner,
        ),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(forward_stream=stream)),
        enable_overlap=True,
        spec_algorithm=SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True),
    )
    run(scheduler)
    bind.assert_called_once_with(stream)
    if requested:
        enable.assert_called_once_with(owned=True)
    else:
        enable.assert_not_called()
    if requested and capable:
        assert scheduler._flexkv_cpu_restore_allocator is allocator
        assert scheduler._flexkv_cpu_owned_pages is owner
    else:
        assert scheduler._flexkv_cpu_restore_allocator is None
        assert scheduler._flexkv_cpu_owned_pages is None


@pytest.mark.parametrize("encoder", [False, True])
@pytest.mark.parametrize("capable", [False, True])
def test_cuda_off_restore_queue_is_independent_of_encoder_owned_mode(encoder, capable, monkeypatch):
    import os

    monkeypatch.setenv("SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES", "0")
    monkeypatch.setenv("SGLANG_DSV41_CUDA_TRACK_FULL_PAGE_USE", "0")
    monkeypatch.setenv("FLEXKV_L2_PROFILE", "dsv41")
    monkeypatch.setenv("FLEXKV_L2_CPU_OWNED_PAGES", "0")
    monkeypatch.setenv("FLEXKV_L2_CPU_PAGE_ALLOC", "0")
    allocator = SimpleNamespace()
    enable = Mock(return_value=allocator if capable else None)
    run = _load_method("scheduler.py", "Scheduler", "_init_flexkv_cpu_restore_pages", {
        "os": os, "envs": envs,
        "current_platform": SimpleNamespace(is_cuda=lambda: True, get_device_capability=lambda i: (12, 0)),
        "get_device": lambda: SimpleNamespace(gpu_id=0),
        "get_exec": lambda: SimpleNamespace(features=SimpleNamespace(enable_encoder_swa_bounded_replay=encoder),
                                             overlap=SimpleNamespace(enable_two_batch_overlap=False)),
        "get_disagg": lambda: SimpleNamespace(disaggregation_mode="prefill"),
        "get_parallel": lambda: SimpleNamespace(pp_size=1, tp_size=8, attn_cp_size=8),
    })
    scheduler = SimpleNamespace(
        tree_cache=SimpleNamespace(set_restore_forward_stream=Mock(), enable_cpu_restore_pages=enable),
        tp_worker=SimpleNamespace(model_runner=SimpleNamespace(forward_stream=object())),
        enable_overlap=True, spec_algorithm=SimpleNamespace(is_none=lambda: False, is_dspark=lambda: True),
    )
    run(scheduler)
    assert scheduler._flexkv_cpu_owned_pages is None
    assert scheduler._flexkv_nonblocking_restore == (not encoder and capable)
    if encoder:
        enable.assert_not_called()
    else:
        enable.assert_called_once_with(owned=False, nonblocking=True)
    assert scheduler._flexkv_cpu_restore_allocator is (allocator if not encoder and capable else None)


class AddReqResult(Enum):
    CONTINUE = auto()
    OTHER = auto()
    SKIP = auto()
    NO_TOKEN = auto()


def _request(rid):
    return Mock(
        rid=rid,
        session=None,
        token_indices_to_pool=None,
        cache_request_handle=CacheRequestHandle(rid, 0),
        init_next_round_input=MagicMock(),
        time_stats=SimpleNamespace(observe_storage_prefetch_ready=MagicMock()),
        beam_group=None,
        kv=SimpleNamespace(holds_mamba=False),
    )


def _scheduler_case(
    *, chunked=False, flexkv=False, fill_chunks=False, defer_shared=None
):
    req = _request("restore")
    leased = {req.rid}
    cache = SimpleNamespace(
        buffer_pipeline=None,
        storage_prefetch_retries=None,
        has_uncommitted_restore=lambda r: r.rid in leased,
        check_hicache_events=MagicMock(),
        check_prefetch_progress=MagicMock(return_value=True),
        pop_prefetch_loaded_span=MagicMock(return_value=(0, None)),
        ready_to_load_host_cache=lambda: -1,
    )
    if defer_shared is not None:
        cache.should_defer_shared_restore = defer_shared
    adder = SimpleNamespace(
        can_run_list=[],
        preempt_list=[],
        new_chunked_req=None,
        fill_chunks=fill_chunks,
        rem_chunk_tokens=16,
        add_one_req=MagicMock(return_value=AddReqResult.OTHER),
        add_chunked_req=MagicMock(return_value=None),
    )
    scheduler = SimpleNamespace(
        grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
        get_prefill_adder_class=lambda: MagicMock(return_value=adder),
        tree_cache=cache,
        processed_tokens_counter=0,
        model_config=object(),
        enable_overlap=False,
        should_yield_to_storage_prefetch=lambda: False,
        _flexkv_layerwise_pipelined=lambda: False,
        spec_algorithm=None,
        hisparse_coordinator=None,
        enable_priority_scheduling=False,
        load_inquirer=SimpleNamespace(_get_num_pending_tokens=MagicMock()),
        enable_hierarchical_cache=False,
        enable_unified_cache_external_linker=False,
        enable_priority_preemption=False,
        is_hybrid_swa=False,
        waiting_queue=[] if chunked else [req],
        chunked_req=req if chunked else None,
        min_free_slots_delayer=None,
        get_num_allocatable_reqs=lambda *_args, **_kwargs: 8,
        policy=SimpleNamespace(
            calc_priority=MagicMock(),
            shortest_prefill_chunk_limit=MagicMock(return_value=None),
        ),
        chunked_prefill_size=16,
        dynamic_chunk_sizer=None,
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=object(), prefill_aware_swa=False)
        ),
        page_size=4,
        token_to_kv_pool_allocator=object(),
        new_token_ratio_tracker=SimpleNamespace(current=0.5),
        max_prefill_tokens=32,
        is_mixed_chunk=False,
        priority_scheduling_preemption_threshold=0,
        max_prefill_bs=8,
        max_running_requests=8,
        dllm_config=None,
        enable_lora=False,
        _update_flexkv_prefetch_window=lambda *_args, **_kwargs: None,
        req_to_token_pool=SimpleNamespace(mamba_allocator=None),
        enable_hicache_storage=False,
        enable_lmcache=False,
        enable_flexkv=flexkv,
        disaggregation_mode=None,
        truncation_align_size=None,
    )
    run = _load_method(
        "scheduler.py",
        "Scheduler",
        "_get_new_batch_prefill_raw",
        {
            "get_schedule": lambda: SimpleNamespace(
                prefill_max_requests=None, prefill_ttft_fill_chunks=fill_chunks
            ),
            "TEST_RETRACT": False,
            "envs": envs,
            "AddReqResult": AddReqResult,
            "DisaggregationMode": SimpleNamespace(PREFILL="prefill"),
            "set_time_batch": MagicMock(),
            "ScheduleBatch": SimpleNamespace(
                init_new=lambda reqs, *_, chunked_req: SimpleNamespace(
                    reqs=reqs, chunked_req=chunked_req, prepare_for_extend=MagicMock()
                )
            ),
            "PrefillStats": SimpleNamespace(from_adder=MagicMock()),
        },
    )
    running = SimpleNamespace(reqs=[], batch_is_full=False, is_empty=lambda: True)
    return req, leased, adder, scheduler, lambda: run(scheduler, None, running)


@pytest.mark.parametrize(
    "soft,existing,worth_waiting,admitted",
    [
        (False, False, True, False),
        (True, False, True, True),
        (True, True, True, False),
        (True, True, False, True),
    ],
)
def test_soft_prefetch_avoids_empty_batch_and_waits_only_when_worthwhile(
    monkeypatch, soft, existing, worth_waiting, admitted
):
    monkeypatch.setenv("SGLANG_FLEXKV_PREFETCH_SOFT_ADMISSION", str(int(soft)))
    req, leased, adder, scheduler, run = _scheduler_case(flexkv=True)
    leased.clear()
    cache = scheduler.tree_cache
    cache.flexkv_prefetch_window = SimpleNamespace(
        queued=True, refresh_local_ready=Mock()
    )
    cache.check_prefetch_progress.return_value = False
    cache.should_wait_for_prefetch = Mock(return_value=worth_waiting)
    if existing:
        adder.can_run_list.append(_request("existing"))
    run()
    assert adder.add_one_req.called is admitted
    req.time_stats.observe_storage_prefetch_ready.assert_called_once_with(False)
    if soft and existing:
        cache.should_wait_for_prefetch.assert_called_once()
    else:
        cache.should_wait_for_prefetch.assert_not_called()


def test_idle_flexkv_retries_admission_after_no_token():
    _, leased, adder, _, run = _scheduler_case(flexkv=True)
    leased.clear()
    adder.add_one_req.side_effect = [AddReqResult.NO_TOKEN, AddReqResult.OTHER]
    run()
    run()
    assert adder.add_one_req.call_count == 2


def test_no_token_preserves_l3_span_until_successful_admission():
    req, leased, adder, scheduler, run = _scheduler_case(flexkv=True)
    leased.clear()
    req.storage_hit_length = 0
    req.storage_hit_start = None
    req.host_hit_is_storage = False
    cache = scheduler.tree_cache
    cache.peek_prefetch_loaded_span = Mock(return_value=(8, 4))
    adder.add_one_req.return_value = AddReqResult.NO_TOKEN
    run()
    assert cache.peek_prefetch_loaded_span.call_count == 2
    assert all(
        args == (req.cache_request_handle,)
        for args, _ in cache.peek_prefetch_loaded_span.call_args_list
    )
    cache.pop_prefetch_loaded_span.assert_not_called()
    assert req.storage_hit_length == 0
    assert req.storage_hit_start is None

    def admit(*_args, **_kwargs):
        adder.can_run_list.append(req)
        return AddReqResult.CONTINUE

    adder.add_one_req.side_effect = admit
    run()
    cache.pop_prefetch_loaded_span.assert_called_once_with(req.cache_request_handle)
    assert req.storage_hit_length == 8
    assert req.storage_hit_start == 4


def test_soft_lookup_new_l3_span_is_counted_before_admission_and_popped_only_on_success():
    req, leased, adder, scheduler, run = _scheduler_case(flexkv=True)
    leased.clear()
    req.storage_hit_length = 0
    req.storage_hit_start = None
    req.host_hit_is_storage = False
    cache = scheduler.tree_cache
    ready = False
    cache.peek_prefetch_loaded_span = Mock(
        side_effect=lambda _: (8, 4) if ready else (0, None)
    )

    def lookup(*_args):
        nonlocal ready
        ready = True

    req.init_next_round_input.side_effect = lookup

    def admit(*_args, **_kwargs):
        assert req.storage_hit_length == 8
        assert req.storage_hit_start == 4
        adder.can_run_list.append(req)
        return AddReqResult.CONTINUE

    adder.add_one_req.side_effect = admit
    run()
    assert cache.peek_prefetch_loaded_span.call_count == 2
    cache.pop_prefetch_loaded_span.assert_called_once_with(req.cache_request_handle)


@pytest.mark.parametrize("chunked", [False, True])
def test_scheduler_defers_restore_rematch_then_resumes_after_commit(chunked):
    req, leased, adder, _, run = _scheduler_case(chunked=chunked)
    run()
    req.init_next_round_input.assert_not_called()
    adder.add_one_req.assert_not_called()
    adder.add_chunked_req.assert_not_called()
    leased.clear()
    run()
    req.init_next_round_input.assert_called_once()
    if chunked:
        adder.add_chunked_req.assert_called_once_with(req, truncation_align_size=None)
    else:
        adder.add_one_req.assert_called_once()


def test_admission_cannot_reject_after_allocating_restore_slots():
    req, leased, adder, _, run = _scheduler_case()
    leased.clear()

    def load_then_reject(*_args, **_kwargs):
        leased.add(req.rid)
        return AddReqResult.OTHER

    adder.add_one_req.side_effect = load_then_reject
    with pytest.raises(RuntimeError, match="rejected after storage load-back"):
        run()
    assert req.rid in leased


def test_skip_cleans_rejected_request_before_trying_a_smaller_one():
    req, leased, adder, scheduler, run = _scheduler_case(fill_chunks=True)
    leased.clear()
    tail = _request("small")
    scheduler.waiting_queue.append(tail)
    req.kv.holds_mamba = True
    freed = []
    req.kv.mamba_pool_idx = SimpleNamespace(unsqueeze=lambda _: "restore-slot")
    req.kv.mamba_needs_clear = True
    req.kv.mamba_cow_src_index = 1
    scheduler.tree_cache.req_to_token_pool = SimpleNamespace(
        mamba_allocator=SimpleNamespace(free=freed.append)
    )

    def admit(candidate, **_kwargs):
        if candidate is req:
            return AddReqResult.SKIP
        assert freed == ["restore-slot"]
        assert req.kv.mamba_pool_idx is None
        assert req.kv.mamba_cow_src_index is None
        assert not req.kv.mamba_needs_clear
        adder.can_run_list.append(candidate)
        return AddReqResult.CONTINUE

    adder.add_one_req.side_effect = admit
    batch, _ = run()
    assert batch.reqs == [tail]
    assert scheduler.waiting_queue == [req]


def test_parked_restore_owner_is_not_part_of_the_backfill_batch():
    owner, _, adder, scheduler, run = _scheduler_case(
        chunked=True, flexkv=True, fill_chunks=True
    )
    owner.inflight_middle_chunks = 1
    owner.prefix_len = 4
    owner.extend_end = 12
    owner.full_untruncated_fill_ids = range(31)
    scheduler.prefill_schedule_time = 100.0
    tail = _request("small")
    scheduler.waiting_queue.append(tail)

    def admit(candidate, **_kwargs):
        adder.can_run_list.append(candidate)
        return AddReqResult.CONTINUE

    adder.add_one_req.side_effect = admit
    batch, _ = run()
    assert batch.reqs == [tail]
    assert batch.chunked_req is None
    assert batch.contains_last_prefill_chunk
    assert scheduler.chunked_req is owner
    assert owner.inflight_middle_chunks == 1
    assert scheduler.policy.calc_priority.call_args.kwargs["lead_prefill_tokens"] == 19


def test_finished_top_up_clears_continuation_before_inflight_accounting():
    owner, leased, adder, scheduler, run = _scheduler_case(
        chunked=True, fill_chunks=True
    )
    leased.clear()
    owner.inflight_middle_chunks = 1
    scheduler.truncation_align_size = 8

    def admit_chunk(req, **_kwargs):
        adder.can_run_list.append(req)
        return req

    adder.add_chunked_req.side_effect = admit_chunk
    adder.top_up_chunked_req = MagicMock(return_value=(8, True))
    batch, _ = run()
    assert batch.reqs == [owner]
    assert batch.contains_last_prefill_chunk
    assert batch.chunked_req is None
    assert scheduler.chunked_req is None
    assert owner.inflight_middle_chunks == 1
    adder.top_up_chunked_req.assert_called_once_with(owner, truncation_align_size=8)


def test_lease_guard_and_shared_restore_deferral_run_at_distinct_stages():
    defer_shared = MagicMock(return_value=True)
    req, leased, adder, _, run = _scheduler_case(defer_shared=defer_shared)
    # A producer with its own lease must not rematch or enter duplicate deferral.
    run()
    req.init_next_round_input.assert_not_called()
    defer_shared.assert_not_called()
    adder.add_one_req.assert_not_called()

    # A waiter with no lease rematches, then defers before allocation/admission.
    leased.clear()
    for _ in range(3):
        run()
    assert req.init_next_round_input.call_count == 3
    assert defer_shared.call_count == 3
    adder.add_one_req.assert_not_called()

    # Once publication/abort clears the shared-prefix marker, admission resumes.
    defer_shared.return_value = False
    run()
    adder.add_one_req.assert_called_once()


@pytest.mark.parametrize("cache_aware", [False, True])
def test_priority_matching_preserves_uncommitted_restore(cache_aware):
    req = SimpleNamespace(
        rid="restore",
        cache_request_handle=CacheRequestHandle("restore", 0),
        origin_input_ids=list(range(4)),
        output_ids=[],
        prefix_len=4,
        extra_key=None,
        cache_salt=None,
    )
    leased = {req.rid}
    matcher = MagicMock()
    cache = SimpleNamespace(
        has_uncommitted_restore=lambda r: r.rid in leased,
        supports_fast_match_prefix=lambda: True,
    )
    if cache_aware:
        policy = SimpleNamespace(tree_cache=cache, waiting_queue_radix_tree=MagicMock())
        run = _load_method(
            "schedule_policy.py",
            "SchedulePolicy",
            "_compute_prefix_matches",
            {
                "match_kv_cache": matcher,
                "IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD": 0,
            },
        )
        invoke = lambda: run(policy, [req], None)
    else:

        class CacheAwarePolicy(Enum):
            TTFT_TARGET = auto()

        class CacheAgnosticPolicy(Enum):
            FCFS = auto()

        policy = SimpleNamespace(
            tree_cache=cache,
            policy=CacheAgnosticPolicy.FCFS,
            _determine_active_policy=lambda _q: CacheAgnosticPolicy.FCFS,
            enable_priority_scheduling=False,
            _touch_waiting_prefixes=lambda *_: None,
        )
        run = _load_method(
            "schedule_policy.py",
            "SchedulePolicy",
            "calc_priority",
            {
                "match_kv_cache": matcher,
                "CacheAwarePolicy": CacheAwarePolicy,
                "CacheAgnosticPolicy": CacheAgnosticPolicy,
                "get_disagg": lambda: SimpleNamespace(disaggregation_mode=None),
            },
        )
        invoke = lambda: run(policy, [req])
    invoke()
    matcher.assert_not_called()
    leased.clear()
    invoke()
    matcher.assert_called_once()
