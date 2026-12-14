"""Unit tests for ReqTimeStats.

ReqTimeStatsBase.__setstate__ rebases perf_counter fields onto the receiving
process's clock anchor. Rebasing a field that was never stamped (0.0) turns
the sentinel into a tiny epsilon (sender_diff - receiver_diff), which defeats
== 0.0 / > 0.0 "was this stamped?" checks downstream. Concretely, a PD decode
server never stamps prefill_finished_time locally; if the sentinel arrives at
the tokenizer as an epsilon, first-token bookkeeping mistakes it for a real
stamp and the TTFT / inter-token-latency histograms record ~node-uptime-sized
garbage samples.

The same "was this stamped?" rule governs the gen_ai.latency.* span attrs: the
ones derived from finished_time are only emitted once it is stamped, and
set_finished_time() closes the trace root span, so they have to be derived
inside that call rather than by the caller.
"""

import json
import pickle
import unittest
from types import SimpleNamespace
from unittest import mock

import sglang.srt.observability.prefill_clock as pc
import sglang.srt.observability.req_time_stats as rts
from sglang.srt.observability.output_lifecycle import (
    OutputBatchTiming,
    _clock_domain,
    OutputTimingSummary,
)
from sglang.srt.observability.trace import SpanAttributes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestRequestLifecycle(CustomTestCase):
    def test_decode_pins_its_own_cold_bootstrap_sample(self):
        self.addCleanup(rts.calibrate_time_diff)
        ns = 10**9
        cache = pc.PrefillClockCache()
        addr = "[::1]:8998"
        with (
            mock.patch.object(pc, "_clock_domain", return_value="prefill-domain"),
            mock.patch.object(pc, "clock_reading", return_value=(201 * ns, 2 * ns)),
        ):
            headers = pc.bootstrap_clock_headers()
        start, end = (101 * ns, ns), (101 * ns + 5, ns + 5)
        cache.observe("other:8998", headers, start, end)
        stats = rts.SchedulerReqTimeStats(
            disagg_mode=rts.DisaggregationMode.DECODE, lifecycle_enabled=True
        )
        with (
            mock.patch.object(rts.time, "time", return_value=101.0),
            mock.patch.object(rts.time, "perf_counter", return_value=1.0),
            mock.patch.object(rts, "_clock_domain", return_value="decode-domain"),
            mock.patch.object(pc, "clock_reading", return_value=start),
            self.assertLogs(rts.logger, "INFO") as logs,
        ):
            stats.set_scheduler_recv_time(
                transition_rid="r",
                bootstrap_room=45,
                bootstrap_host="::1",
                bootstrap_port=8998,
                prefill_clock_cache=cache,
            )
            cache.observe(addr, headers, start, end)
            stats.enter_stage(rts.LifecycleStage.DECODE_PREALLOC, 1.1)
            cache.observe(addr, headers, (102 * ns, 2 * ns), (102 * ns, 2 * ns))
            stats.mark_lifecycle_terminal(retraction_count=0, optimistic_attempts=0, ts=2)
        prepare, prealloc, finished = [json.loads(r.getMessage()) for r in logs.records]
        self.assertNotIn("prefill_clock", prepare)
        self.assertEqual(prealloc["clock_id"], "decode-domain")
        expected = {
            "bootstrap_addr": addr,
            "clock_id": "prefill-domain",
            "wall_minus_mono_ns": 199 * ns,
            "offset_ns": 100 * ns - 2,
            "error_ns": 3,
            "sampled_at_ns": 101 * ns + 2,
        }
        summary = pickle.loads(pickle.dumps(stats)).lifecycle_summary()
        for record in (prealloc, finished, summary):
            self.assertEqual(record["bootstrap_addr"], addr)
            self.assertEqual(record["prefill_clock"], expected)
        self.assertEqual(summary["stage_history"][-1]["timestamp_ns"], 102 * ns)
        self.assertEqual(summary["total_ms"], 1000)

    def test_clock_sample_refuses_stale_wall_steps_and_invalid_responses(self):
        ns = 10**9
        addr = "p:8998"
        cache = pc.PrefillClockCache()
        with (
            mock.patch.object(pc, "_clock_domain", return_value="prefill-domain"),
            mock.patch.object(pc, "clock_reading", return_value=(80 * ns, 2 * ns)),
        ):
            headers = pc.bootstrap_clock_headers()
        start, end = (100 * ns, ns), (100 * ns + 2, ns + 2)
        cache.observe(addr, headers, start, end)
        sample = cache.samples[addr]
        with mock.patch.object(pc, "clock_reading", return_value=end):
            self.assertTrue(sample.applies(start[0], start[1], start[1]))
            self.assertFalse(sample.applies(131 * ns, 32 * ns, 32 * ns))
            self.assertFalse(sample.applies(100 * ns, ns, 32 * ns))
            self.assertFalse(sample.applies(101 * ns, ns, ns))
        with mock.patch.object(pc, "clock_reading", return_value=(102 * ns, 2 * ns)):
            self.assertFalse(sample.applies(start[0], start[1], start[1]))
        for reply_headers, stopped in (
            ({}, end),  # old bootstrap server
            ({**headers, "X-SGLang-Prefill-Realtime-Ns": "invalid"}, end),
            (headers, (101 * ns, 2 * ns)),  # too slow
            (headers, (100 * ns + 3_000_000, ns + 2)),  # stepped during request
        ):
            cache.observe(addr, headers, start, end)
            cache.observe(addr, reply_headers, start, stopped)
            self.assertNotIn(addr, cache.samples)

    def test_transition_residence_revisits_and_terminal_are_not_token_events(self):
        for summary in (False, True):
            stats = rts.SchedulerReqTimeStats(
                disagg_mode=rts.DisaggregationMode.DECODE,
                lifecycle_enabled=summary,
                transitions_enabled=True,
            )
            with (
                self.subTest(summary=summary),
                self.assertLogs(rts.logger, "INFO") as logs,
            ):
                stats.set_scheduler_recv_time(1, transition_rid="r", bootstrap_room=45)
                stats.set_last_decode_finish_time(2)
                stats.set_last_decode_finish_time(3)
                stats.enter_stage(rts.LifecycleStage.DECODE_RETRACTED, 5)
                stats.set_last_decode_finish_time(6)
                for ts in (8, 9):  # A second terminal notification must be a no-op.
                    stats.mark_lifecycle_terminal(
                        retraction_count=1, optimistic_attempts=0, ts=ts
                    )
            events = [json.loads(record.getMessage()) for record in logs.records]
            self.assertEqual(
                [(e["to"], e["prev_ms"]) for e in events],
                [
                    ("prepare", 0),
                    ("decode_running", 1000),
                    ("decode_retracted", 3000),
                    ("decode_running", 1000),
                    ("finished", 2000),
                ],
            )
            self.assertEqual(events[-1]["elapsed_ms"], 7000)
            self.assertTrue(
                all(
                    e["event"] == "request.transition"
                    and e["rid"] == "r"
                    and e["role"] == "decode"
                    for e in events
                )
            )
            timestamps = [e["timestamp_ns"] for e in events]
            self.assertEqual(
                [t - timestamps[0] for t in timestamps],
                [0, 10**9, 4 * 10**9, 5 * 10**9, 7 * 10**9],
            )
            result = pickle.loads(pickle.dumps(stats)).lifecycle_summary()
            if summary:
                self.assertEqual(
                    result["stage_history"],
                    [
                        {"stage": e["to"], "timestamp_ns": e["timestamp_ns"]}
                        for e in events
                    ],
                )
            else:
                self.assertEqual(result, {})

    def test_optimistic_prefill_wait_is_not_reported_as_transfer(self):
        stats = rts.SchedulerReqTimeStats(
            disagg_mode=rts.DisaggregationMode.PREFILL, lifecycle_enabled=True
        )
        stats.set_scheduler_recv_time(1)
        stats.set_prefill_bootstrap_queue_entry_time(2)
        stats.set_wait_queue_entry_time(3)
        stats.set_forward_entry_time(4)
        stats.set_last_chunked_prefill_finish_time(5)
        stats.set_prefill_finished_time(6)
        stats.set_prefill_transfer_queue_entry_time(7, pending_bootstrap=True)
        stats.set_bootstrap_done_time(10)
        stats.set_prefill_kv_transfer_finish_time(11)
        stats.set_completion_time(12)
        stats.mark_lifecycle_terminal(retraction_count=0, optimistic_attempts=1, ts=13)
        summary = pickle.loads(pickle.dumps(stats)).lifecycle_summary()
        self.assertEqual(summary["state_ms"]["prefill_inflight_bootstrap"], 3000)
        self.assertEqual(summary["state_ms"]["prefill_inflight"], 1000)
        self.assertEqual(summary["prefill_chunks"], 2)
        self.assertEqual(sum(summary["state_ms"].values()), summary["total_ms"])

    def test_missing_time_namespace_on_old_and_new_linux(self):
        self.addCleanup(_clock_domain.cache_clear)
        for version, expected in (("5.4.119-19", True), ("6.8.0", False)):
            with (
                self.subTest(version=version),
                mock.patch("pathlib.Path.read_text", return_value="same-boot"),
                mock.patch("os.readlink", side_effect=FileNotFoundError),
                mock.patch(
                    "os.uname",
                    return_value=SimpleNamespace(release=version),
                    create=True,
                ),
            ):
                _clock_domain.cache_clear()
                spans = OutputBatchTiming.scheduler_sending().tokenizer_received()
                self.assertEqual("scheduler_to_tokenizer_direct" in spans, expected)

    def test_output_summary_omits_foreign_clock_but_preserves_local_work(self):
        timing = OutputBatchTiming("other-node", 10**18, "detok", 100, 108, 110)
        totals = OutputTimingSummary()
        for done in (108, 118):
            timing.detokenizer_done_ns = done
            timing.detokenizer_send_ns = done + 2
            with mock.patch(
                "sglang.srt.observability.output_lifecycle._clock_domain",
                return_value="tokenizer",
            ):
                totals.observe(timing.tokenizer_received())
        result = totals.as_dict()
        self.assertEqual(
            set(result), {"detokenizer_processing", "detokenizer_before_send"}
        )
        self.assertEqual(
            result["detokenizer_processing"],
            {"count": 2, "first_ms": 8e-6, "max_ms": 18e-6, "total_ms": 26e-6},
        )


class TestSetstatePreservesUnsetTimeSentinels(CustomTestCase):
    def test_two_hop_round_trip(self):
        src = rts.SchedulerReqTimeStats()
        src.enable_metrics = True
        src.wait_queue_entry_time = 123.456
        src.prefill_finished_time = 0.0

        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_000.0):
            blob = pickle.dumps(src)
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_005.0):
            hop1 = pickle.loads(blob)
            blob2 = pickle.dumps(hop1)
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_009.0):
            hop2 = pickle.loads(blob2)

        self.assertEqual(hop2.prefill_finished_time, 0.0)
        self.assertAlmostEqual(hop2.wait_queue_entry_time, 123.456 - 9.0)


class TestOutputMetaInfo(CustomTestCase):
    def test_first_token_latency_requires_valid_timestamps(self):
        for created, first, expected in (
            (1.0, 1.5, 0.5),
            (0.0, 1.5, None),
            (1.0, 0.0, None),
            (1.0, 1.0, None),
            (1.0, 0.5, None),
        ):
            with self.subTest(created=created, first=first):
                stats = rts.APIServerReqTimeStats()
                stats.created_time = created
                stats.first_token_time = first
                meta_info = stats.convert_to_output_meta_info()
                if expected is None:
                    self.assertNotIn("first_token_latency", meta_info)
                else:
                    self.assertAlmostEqual(meta_info["first_token_latency"], expected)

    def test_tpot_excludes_first_token_from_denominator(self):
        stats = rts.APIServerReqTimeStats()
        stats.created_time = 1.0
        stats.first_token_time = 1.5
        stats.finished_time = 3.5
        # 101 completion tokens, 100 of them in the 2.0s decode interval.
        self.assertAlmostEqual(stats.get_time_per_output_token(101), 0.02)
        self.assertAlmostEqual(stats.get_decode_throughput(101), 50.0)
        meta_info = stats.convert_to_output_meta_info(completion_tokens=101)
        self.assertAlmostEqual(meta_info["decode_throughput"], 50.0)

    def test_tpot_undefined_cases(self):
        for first, finished, completion_tokens in (
            # Single-batch finish: first token stamped in the same batch.
            (3.5, 3.5, 40),
            # First token never stamped.
            (0.0, 3.5, 40),
            # One or zero output tokens: no decode interval to measure.
            (1.5, 3.5, 1),
            (1.5, 3.5, 0),
        ):
            with self.subTest(
                first=first, finished=finished, completion_tokens=completion_tokens
            ):
                stats = rts.APIServerReqTimeStats()
                stats.created_time = 1.0
                stats.first_token_time = first
                stats.finished_time = finished
                self.assertIsNone(stats.get_time_per_output_token(completion_tokens))
                self.assertIsNone(stats.get_decode_throughput(completion_tokens))
                meta_info = stats.convert_to_output_meta_info(
                    completion_tokens=completion_tokens
                )
                self.assertNotIn("decode_throughput", meta_info)


class TestConvertToGenAiSpanAttrs(CustomTestCase):
    def _stats_after_first_token(self) -> rts.APIServerReqTimeStats:
        stats = rts.APIServerReqTimeStats()
        stats.created_time = 1.0
        stats.api_server_dispatch_finish_time = 1.1
        stats.first_token_time = 1.5
        return stats

    def test_prefill_without_finished_time_omits_e2e_and_decode(self):
        attrs = self._stats_after_first_token().convert_to_gen_ai_span_attrs()
        self.assertIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL, attrs)
        self.assertIn(SpanAttributes.GEN_AI_LATENCY_TIME_TO_FIRST_TOKEN, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_E2E, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE, attrs)
        self.assertNotIn(SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE, attrs)

    def test_finished_time_populates_e2e_and_decode(self):
        stats = self._stats_after_first_token()
        stats.finished_time = 2.0
        attrs = stats.convert_to_gen_ai_span_attrs()
        self.assertAlmostEqual(attrs[SpanAttributes.GEN_AI_LATENCY_E2E], 1.0)
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE], 0.5
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL], 0.4
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE], 0.9
        )


class TestSetFinishedTimeSpanAttrs(CustomTestCase):
    def _tracing_stats(self) -> rts.APIServerReqTimeStats:
        stats = rts.APIServerReqTimeStats()
        stats.trace_ctx = mock.MagicMock()
        stats.trace_ctx.tracing_enable = True
        return stats

    def test_passes_caller_attrs_into_trace_req_finish(self):
        stats = self._tracing_stats()

        stats.set_finished_time(ts=1.25, span_attrs={"gen_ai.request.id": "rid-1"})

        self.assertEqual(stats.finished_time, 1.25)
        stats.trace_ctx.trace_req_finish.assert_called_once_with(
            mock.ANY, attrs={"gen_ai.request.id": "rid-1"}
        )

    def test_merges_latency_attrs_derived_from_finished_time(self):
        stats = self._tracing_stats()
        stats.created_time = 1.0
        stats.api_server_dispatch_finish_time = 1.1
        stats.first_token_time = 1.5

        stats.set_finished_time(ts=2.0, span_attrs={"gen_ai.request.id": "rid-1"})

        attrs = stats.trace_ctx.trace_req_finish.call_args.kwargs["attrs"]
        self.assertEqual(attrs["gen_ai.request.id"], "rid-1")
        self.assertAlmostEqual(attrs[SpanAttributes.GEN_AI_LATENCY_E2E], 1.0)
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_DECODE], 0.5
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_INFERENCE], 0.9
        )
        self.assertAlmostEqual(
            attrs[SpanAttributes.GEN_AI_LATENCY_TIME_IN_MODEL_PREFILL], 0.4
        )

    def test_caller_attrs_not_mutated(self):
        stats = self._tracing_stats()
        stats.created_time = 1.0
        caller_attrs = {"gen_ai.request.id": "rid-1"}

        stats.set_finished_time(ts=2.0, span_attrs=caller_attrs)

        self.assertEqual(caller_attrs, {"gen_ai.request.id": "rid-1"})


class TestQueueTimeAcrossRetraction(CustomTestCase):
    """A retracted request re-enters the waiting queue after its first forward.

    queue_time must be the total time spent waiting across every entry. It used
    to be first-forward minus the latest queue entry, which went negative.
    """

    T0 = 1000.0

    def _stats(self, disagg_mode=rts.DisaggregationMode.NULL):
        stats = rts.SchedulerReqTimeStats(disagg_mode=disagg_mode)
        stats.enable_metrics = True
        stats.metrics_collector = mock.MagicMock()
        return stats

    def _retract_once(self, stats, forward_calls=(0.10,), readmit_calls=(1.50,)):
        # waits: [0.00, 0.10) before the first forward, [1.00, 1.50) after retraction
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        for dt in forward_calls:
            stats.set_forward_entry_time(self.T0 + dt)
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        for dt in readmit_calls:
            stats.set_forward_entry_time(self.T0 + dt)
        stats.set_completion_time(self.T0 + 2.00)

    def test_retracted_request_reports_total_queue_time(self):
        stats = self._stats()
        self._retract_once(stats)

        self.assertAlmostEqual(stats.convert_to_output_meta_info()["queue_time"], 0.6)
        with mock.patch.object(rts, "SGLANG_TEST_REQUEST_TIME_STATS", True):
            self.assertIn("queue_duration=600.00ms", stats.convert_to_duration())

    def test_queue_time_survives_clock_rebase_across_hops(self):
        stats = self._stats()
        self._retract_once(stats)

        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_000.0):
            blob = pickle.dumps(stats)
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_005.0):
            blob = pickle.dumps(pickle.loads(blob))
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_009.0):
            tokenizer_side = pickle.loads(blob)

        self.assertAlmostEqual(tokenizer_side.get_queueing_time(), 0.6)

    def test_prefill_chunks_do_not_extend_queue_time(self):
        stats = self._stats()
        self._retract_once(
            stats, forward_calls=(0.10, 0.30, 0.50), readmit_calls=(1.50, 1.70)
        )

        self.assertAlmostEqual(stats.get_queueing_time(), 0.6)

    def test_queue_time_histogram_keeps_one_first_wait_sample(self):
        stats = self._stats()
        self._retract_once(stats)

        stats.metrics_collector.observe_queue_time.assert_called_once()
        (sample,) = stats.metrics_collector.observe_queue_time.call_args.args
        self.assertAlmostEqual(sample, 0.1)

    def test_decode_rebootstrap_counts_both_waits(self):
        stats = self._stats(disagg_mode=rts.DisaggregationMode.DECODE)
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        stats.set_forward_entry_time(self.T0 + 0.10)
        # held for re-bootstrap: not in the waiting queue until [1.00, 1.25)
        stats.set_retract_time(self.T0 + 0.50)
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        stats.set_forward_entry_time(self.T0 + 1.25)
        stats.set_quick_finish_time(self.T0 + 1.30)

        self.assertAlmostEqual(stats.get_queueing_time(), 0.35)

    def test_prefill_retry_reset_discards_earlier_attempt_waits(self):
        stats = self._stats(disagg_mode=rts.DisaggregationMode.PREFILL)
        stats.set_wait_queue_entry_time(self.T0 + 0.00)
        stats.set_forward_entry_time(self.T0 + 0.30)
        stats.reset_prefill_retry_time()
        stats.set_wait_queue_entry_time(self.T0 + 1.00)
        stats.set_forward_entry_time(self.T0 + 1.20)

        self.assertAlmostEqual(stats.get_queueing_time(), 0.2)


class TestStorageAdmissionWait(CustomTestCase):
    def _stats(self):
        stats = rts.SchedulerReqTimeStats(
            enable_metrics=True, metrics_collector=mock.MagicMock()
        )
        stats.set_wait_queue_entry_time(100.0)
        return stats

    def test_blocked_polls_accumulate_wait_episodes(self):
        stats = self._stats()
        for observe, output_key in (
            (stats.observe_storage_prefetch_ready, "storage_prefetch_wait"),
            (stats.observe_storage_staging_ready, "storage_staging_wait"),
        ):
            with (
                self.subTest(gate=output_key),
                mock.patch.object(rts.time, "perf_counter") as clock,
            ):
                for ts, ready in (
                    (100.0, True),
                    (100.1, False),
                    (100.15, False),
                    (100.2, False),
                    (100.3, True),
                    (100.4, True),
                    (100.5, False),
                    (100.6, True),
                ):
                    clock.return_value = ts
                    observe(ready)
                    if not ready:
                        self.assertNotIn(
                            output_key, stats.convert_to_output_meta_info()
                        )
                self.assertAlmostEqual(
                    stats.convert_to_output_meta_info()[output_key], 0.3
                )

    def test_zero_missing_and_open_intervals_survive_serialization(self):
        stats = self._stats()
        stats.observe_storage_prefetch_ready(True)
        stats.observe_storage_staging_ready(True)
        zero = pickle.loads(pickle.dumps(stats)).convert_to_output_meta_info()
        self.assertEqual(zero["storage_prefetch_wait"], 0.0)
        self.assertEqual(zero["storage_staging_wait"], 0.0)

        with mock.patch.object(rts.time, "perf_counter", return_value=100.1):
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_staging_ready(False)
        incomplete = pickle.loads(pickle.dumps(stats)).convert_to_output_meta_info()
        self.assertNotIn("storage_prefetch_wait", incomplete)
        self.assertNotIn("storage_staging_wait", incomplete)

        legacy = rts.SchedulerReqTimeStats()
        legacy.__setstate__({"has_timing_data": True, "queue_duration_s": 1.0})
        missing = pickle.loads(pickle.dumps(legacy)).convert_to_output_meta_info()
        self.assertNotIn("storage_prefetch_wait", missing)
        self.assertNotIn("storage_staging_wait", missing)

    def test_overlap_retraction_clock_rebase_and_retry(self):
        stats = self._stats()
        with mock.patch.object(
            rts.time, "perf_counter", side_effect=[100.1, 100.2, 100.4, 100.5]
        ):
            stats.observe_storage_staging_ready(False)
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
            stats.observe_storage_staging_ready(True)
        stats.set_forward_entry_time(100.6)
        stats.set_wait_queue_entry_time(101.0)
        with mock.patch.object(rts.time, "perf_counter", side_effect=[101.1, 101.4]):
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
        stats.set_forward_entry_time(101.5)

        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_000.0):
            blob = pickle.dumps(stats)
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_005.0):
            blob = pickle.dumps(pickle.loads(blob))
        with mock.patch.object(rts, "global_diff_realtime_monotonic", 1_000_009.0):
            meta = pickle.loads(blob).convert_to_output_meta_info()
        self.assertAlmostEqual(meta["storage_prefetch_wait"], 0.5)
        self.assertAlmostEqual(meta["storage_staging_wait"], 0.4)
        self.assertAlmostEqual(meta["queue_time"], 1.1)

        with mock.patch.object(rts.time, "perf_counter", return_value=102.0):
            stats.observe_storage_staging_ready(False)
        stats.reset_prefill_retry_time()
        stats.set_wait_queue_entry_time(103.0)
        meta = stats.convert_to_output_meta_info()
        self.assertEqual(meta["storage_prefetch_wait"], 0.0)
        self.assertEqual(meta["storage_staging_wait"], 0.0)

    def test_metrics_disabled_and_decode_do_not_record_local_prefetch(self):
        for stats in (
            rts.SchedulerReqTimeStats(),
            rts.SchedulerReqTimeStats(
                enable_metrics=True,
                metrics_collector=mock.MagicMock(),
                disagg_mode=rts.DisaggregationMode.DECODE,
            ),
        ):
            stats.set_wait_queue_entry_time(100.0)
            stats.observe_storage_prefetch_ready(False)
            stats.observe_storage_prefetch_ready(True)
            stats.observe_storage_staging_ready(False)
            stats.observe_storage_staging_ready(True)
            meta = stats.convert_to_output_meta_info()
            self.assertNotIn("storage_prefetch_wait", meta)
            self.assertNotIn("storage_staging_wait", meta)


if __name__ == "__main__":
    unittest.main()
