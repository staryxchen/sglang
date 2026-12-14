"""Prometheus prefill batch and backlog gauges across scheduler transitions."""

import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import prometheus_client

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.observability.metrics_collector import (
    QueueCount,
    SchedulerMetricsCollector,
    SchedulerMetricsCollectorContext,
)
from sglang.srt.runtime_context import get_context, get_parallel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestLastPrefillBatchMetric(CustomTestCase):
    def setUp(self):
        clock = patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.time.perf_counter"
        )
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.clock.return_value = 90.0
        timer = patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.ENABLE_METRICS_DEVICE_TIMER",
            False,
        )
        timer.start()
        self.addCleanup(timer.stop)
        override = get_context().override_server_args(
            model_path="dummy",
            enable_metrics=True,
            enable_mfu_metrics=False,
            enable_forward_pass_metrics=False,
            decode_log_interval=1,
        )
        server_args = override.install()
        self.addCleanup(override.restore)
        enter_scope(
            self,
            get_parallel().override(
                tp_size=1,
                pp_size=1,
                tp_rank=0,
                attn_tp_rank=0,
                attn_cp_rank=0,
                attn_dp_rank=0,
                moe_ep_rank=0,
                dp_rank=0,
                moe_ep_size=1,
                moe_dp_size=1,
                moe_tp_size=1,
            ),
        )
        self.registry = prometheus_client.CollectorRegistry()
        with patch.multiple(
            prometheus_client,
            **{
                name: partial(getattr(prometheus_client, name), registry=self.registry)
                for name in ("Gauge", "Counter", "Histogram", "Summary")
            },
        ):
            self.collector = SchedulerMetricsCollector(
                labels={"model_name": "test", "moe_ep_rank": 0}, server_args=server_args
            )

        scheduler = Scheduler.__new__(Scheduler)
        scheduler.server_args = server_args
        scheduler.device = "cpu"
        scheduler.running_batch = ScheduleBatch(reqs=[])
        scheduler.last_batch = None
        scheduler.chunked_req = None
        scheduler.enable_overlap = False
        scheduler.enable_overlap_mlx = False
        scheduler.enable_hisparse = False
        scheduler.enable_hierarchical_cache = False
        scheduler.enable_hicache_storage = False
        scheduler.enable_lmcache = False
        scheduler.enable_lora = False
        scheduler.enable_priority_scheduling = False
        scheduler._engine_paused = False
        scheduler.decode_offload_manager = None
        scheduler.waiting_queue = []
        scheduler.grammar_manager = MagicMock()
        scheduler.grammar_manager.grammar_queue = []
        scheduler.dllm_manager = MagicMock()
        scheduler.dllm_manager.any_staging_reqs.return_value = False
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)
        scheduler.pool_stats_observer = MagicMock()
        scheduler.pool_stats_observer.get_pool_stats.return_value = PoolStats(
            full_num_used=0,
            full_token_usage=0.0,
            full_available_size=1000,
            full_evictable_size=0,
        )
        scheduler.pool_stats_observer.streaming_session_count.return_value = 0
        scheduler.pool_stats_observer.session_held_tokens.return_value = 0
        scheduler.kv_events_publisher = MagicMock()
        scheduler.maybe_send_health_check_signal = MagicMock()
        scheduler.publish_load_snapshot = MagicMock(return_value=None)
        scheduler.load_publisher = MagicMock()
        scheduler.load_inquirer = MagicMock()
        scheduler._last_stall_publish_ts = float("-inf")
        scheduler.dp_attn_adapter = MagicMock()
        scheduler.tp_workers = []
        scheduler.tp_worker = SimpleNamespace(model_runner=SimpleNamespace())
        scheduler.draft_worker = None
        self.scheduler = scheduler
        self.reporter = SchedulerMetricsReporter(
            scheduler=scheduler,
            metrics_collector_context=SchedulerMetricsCollectorContext(
                enable_metrics=True,
                is_stats_logging_rank=False,
                current_scheduler_metrics_enabled=True,
                enable_kv_cache_events=False,
                collector=self.collector,
            ),
            metrics_collector=self.collector,
        )
        scheduler.metrics_reporter = self.reporter
        scheduler.scheduler_stage_metrics = self.reporter.scheduler_stage_metrics

    def _sample(self, name="last_prefill_batch_num_new_reqs"):
        return self.registry.get_sample_value(
            f"sglang:{name}", labels={"model_name": "test", "moe_ep_rank": "0"}
        )

    def _prefill(self, num_new_seqs=4):
        reqs = [SimpleNamespace(seqlen=8, routing_key=None) for _ in range(5)]
        batch = ScheduleBatch(reqs=reqs, forward_iter=1)
        self.scheduler.running_batch = batch
        self.reporter.report_prefill_stats(
            batch=batch,
            prefill_stats=PrefillStats(
                log_input_tokens=32,
                log_hit_tokens=0,
                new_token_ratio=1.0,
                num_running_reqs=QueueCount(total=len(reqs)),
                num_new_seqs=num_new_seqs,
            ),
            can_run_cuda_graph=False,
        )
        self.reporter.log_batch_result_stats(batch, GenerationBatchResult())
        return batch

    def _idle_at(self, now):
        self.clock.return_value = now
        self.scheduler.running_batch = ScheduleBatch(reqs=[])
        self.reporter._maybe_log_idle_metrics()

    def test_prefill_backlog_tracks_admission_and_chunk_fill(self):
        def backlog():
            return self._sample("num_waiting_tokens"), self._sample(
                "prefill_pending_tokens"
            )

        self.assertEqual(backlog(), (0, 0))
        req = SimpleNamespace(
            origin_input_ids=range(1000),
            output_ids=range(80),
            prefix_len=200,
            extend_end=None,
        )
        scheduler = self.scheduler
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
            queue=[SimpleNamespace(origin_input_ids=range(72))]
        )
        scheduler.waiting_queue = [req, SimpleNamespace(origin_input_ids=range(120))]
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (1120, 0))

        scheduler.chunked_req = scheduler.waiting_queue.pop(0)
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (120, 800))
        req.extend_end = 450
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (120, 550))
        # A retracted request can extend past the original prompt.
        req.extend_end = 1080
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (120, 0))
        scheduler.chunked_req = None
        scheduler.waiting_queue.clear()
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (0, 0))

        scheduler.waiting_queue.append(req)
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        self.reporter.report_pending_tokens()
        self.assertEqual(backlog(), (0, 0))

    def test_running_gauge_clears_immediately_but_prefill_count_expires_at_30s(self):
        self._prefill()
        self.assertEqual(self._sample(), 4)
        self.assertEqual(self._sample("num_running_reqs"), 5)
        self._idle_at(100.0)
        self.assertEqual(self._sample("num_running_reqs"), 0)
        self.assertEqual(self._sample(), 4)
        self._idle_at(129.999)
        self.assertEqual(self._sample(), 4)
        self._idle_at(130.0)
        self.assertEqual(self._sample(), 0)

    def test_completed_decode_retains_latest_prefill_and_restarts_idle_window(self):
        batch = self._prefill()
        self._prefill(num_new_seqs=2)
        self.assertEqual(self._sample(), 2)
        self._idle_at(100.0)
        self.clock.return_value = 129.0
        self.scheduler.running_batch = batch
        self.reporter.report_decode_stats(can_run_cuda_graph=False, running_batch=batch)
        self.reporter.log_batch_result_stats(batch, GenerationBatchResult())
        self.assertEqual(self._sample(), 2)
        self._idle_at(130.0)
        self._idle_at(159.999)
        self.assertEqual(self._sample(), 2)
        self._idle_at(160.0)
        self.assertEqual(self._sample(), 0)

    def test_pause_with_queued_or_held_requests_does_not_accumulate_idle_time(self):
        for index, held in enumerate((False, True)):
            with self.subTest(held=held):
                offset = index * 300.0
                self.scheduler._engine_paused = False
                self.scheduler.disaggregation_mode = DisaggregationMode.NULL
                self._prefill()
                self._idle_at(offset + 100.0)
                req = SimpleNamespace(origin_input_ids=range(8))
                if held:
                    self.scheduler.disaggregation_mode = DisaggregationMode.DECODE
                    self.scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
                        queue=[], retracted_queue=[req]
                    )
                    self.scheduler.disagg_decode_transfer_queue = SimpleNamespace(
                        queue=[], num_pending_deferred_releases=lambda: 0
                    )
                    self.scheduler.decode_offload_manager = None
                else:
                    self.scheduler.waiting_queue = [req]
                self.clock.return_value = offset + 200.0
                self.scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))
                self.assertEqual(self._sample(), 4)
                if not held:
                    self.assertEqual(self._sample("num_queue_reqs"), 1)
                self._idle_at(offset + 260.0)
                self.assertEqual(self._sample(), 4)
                self.scheduler.waiting_queue = []
                if held:
                    self.scheduler.disagg_decode_prealloc_queue.retracted_queue = []
                self._idle_at(offset + 270.0)
                self._idle_at(offset + 299.999)
                self.assertEqual(self._sample(), 4)
                self._idle_at(offset + 300.0)
                self.assertEqual(self._sample(), 0)

    def test_stalled_on_idle_restarts_window_even_without_a_completed_batch(self):
        self._prefill()
        self._idle_at(100.0)
        self.scheduler.waiting_queue = [SimpleNamespace()]
        self.clock.return_value = 120.0
        self.scheduler.on_idle()
        self.scheduler.waiting_queue = []
        self._idle_at(121.0)
        self._idle_at(150.999)
        self.assertEqual(self._sample(), 4)
        self._idle_at(151.0)
        self.assertEqual(self._sample(), 0)


if __name__ == "__main__":
    unittest.main()
