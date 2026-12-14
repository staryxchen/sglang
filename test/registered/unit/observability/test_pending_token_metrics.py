"""Unit tests for waiting, chunked prefill, and uncached pending token metrics."""

import types
import unittest
from array import array
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.observability.metrics_collector import (
    SchedulerMetricsCollector,
    SchedulerStats,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeReq:
    def __init__(
        self,
        prompt_len,
        *,
        token_ids=None,
        output_len=0,
        prefix_len=0,
        num_matched_prefix_tokens=0,
        extend_end=None,
    ):
        self.origin_input_ids = array(
            "q", token_ids if token_ids is not None else [1] * prompt_len
        )
        self.output_ids = [0] * output_len
        self.prefix_len = prefix_len
        self.num_matched_prefix_tokens = num_matched_prefix_tokens
        self.extra_key = None
        self.cache_salt = None
        self.extend_end = extend_end
        self.session = None

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)


def _make_reporter(scheduler, *, enabled=True):
    reporter = SchedulerMetricsReporter.__new__(SchedulerMetricsReporter)
    reporter.scheduler = scheduler
    reporter.current_scheduler_metrics_enabled = enabled
    reporter.stats = SchedulerStats()
    reporter.metrics_collector = Mock()
    reporter._waiting_prefix_probe_budget = 0
    reporter._waiting_prefix_probe_cursor = 0
    return reporter, reporter.metrics_collector


class TestPendingTokenMetrics(unittest.TestCase):
    def test_waiting_and_chunked_pending_tokens(self):
        scheduler = types.SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            waiting_queue=[
                _FakeReq(120, num_matched_prefix_tokens=80),
                _FakeReq(80),
            ],
            chunked_req=_FakeReq(1000, prefix_len=200, extend_end=450),
        )
        reporter, collector = _make_reporter(scheduler)
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_called_once_with(550, 200, 120)
        self.assertEqual(reporter.stats.approximate_uncached_tokens_waiting, 120)
        collector.reset_mock()
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_not_called()
        scheduler.chunked_req = None
        scheduler.waiting_queue = []
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_called_once_with(0, 0, 0)

    def test_retracted_request_excludes_output_ids(self):
        scheduler = types.SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            waiting_queue=[_FakeReq(100, output_len=50, num_matched_prefix_tokens=40)],
            chunked_req=_FakeReq(200, output_len=30, prefix_len=80),
        )
        reporter, _ = _make_reporter(scheduler)
        self.assertEqual(reporter._compute_pending_tokens(), (120, 100, 60))

    def test_decode_mode_reports_zero(self):
        scheduler = types.SimpleNamespace(
            disaggregation_mode=DisaggregationMode.DECODE,
            waiting_queue=[_FakeReq(1000)],
            chunked_req=_FakeReq(2000),
        )
        reporter, _ = _make_reporter(scheduler)
        self.assertEqual(reporter._compute_pending_tokens(), (0, 0, 0))

    def test_disabled_metrics_do_not_probe(self):
        reporter, collector = _make_reporter(None, enabled=False)
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_not_called()

    def test_radix_cache_l1_readonly_probe_and_evicted_boundary(self):
        tree = RadixCache.create_simulated(page_size=64)
        tree.insert(
            InsertParams(
                key=RadixKey(array("q", range(256))),
                value=torch.arange(256, dtype=torch.int64),
            )
        )
        req = _FakeReq(300, token_ids=list(range(192)) + [9999] * 108)
        scheduler = types.SimpleNamespace(
            disaggregation_mode=DisaggregationMode.NULL,
            waiting_queue=[req],
            chunked_req=None,
            tree_cache=tree,
        )
        reporter, collector = _make_reporter(scheduler)
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_called_once_with(0, 300, 108)
        child = next(iter(tree.root_node.children.values()))
        self.assertEqual(len(child.key), 256)
        child.value = None
        req._waiting_l1_prefix_probe = None
        collector.reset_mock()
        reporter.report_pending_tokens()
        collector.log_pending_tokens.assert_called_once_with(0, 300, 300)

    def test_waiting_probe_ttl_and_flexkv_fallback(self):
        tree = types.SimpleNamespace(
            disable=False,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=900),
        )
        req = _FakeReq(1000)
        reporter, _ = _make_reporter(
            types.SimpleNamespace(
                disaggregation_mode=DisaggregationMode.NULL,
                waiting_queue=[req],
                chunked_req=None,
                tree_cache=tree,
            )
        )
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.time.monotonic",
            side_effect=[10.0, 10.1, 10.6],
        ):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 100))
            reporter._compute_pending_tokens()
            self.assertEqual(tree.match_prefix_len_readonly.call_count, 1)
            tree.match_prefix_len_readonly.return_value = 950
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 50))
            self.assertEqual(tree.match_prefix_len_readonly.call_count, 2)
        req._pending_prefix_probe_valid = True
        req.num_matched_prefix_tokens = 980
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 20))

    def test_readonly_probe_preserves_namespace_and_swa_tail(self):
        tree = types.SimpleNamespace(
            disable=False,
            swa_reprefill_tail_tokens=lambda: 64,
            match_prefix_len_readonly=Mock(return_value=128),
        )
        req = _FakeReq(256)
        req.extra_key = "adapter"
        req.cache_salt = "tenant"
        reporter, _ = _make_reporter(types.SimpleNamespace(tree_cache=tree))
        self.assertEqual(reporter._waiting_l1_matched_tokens(req, 10.0), 128)
        key = tree.match_prefix_len_readonly.call_args.args[0]
        self.assertEqual(
            (key.extra_key, key.cache_salt, len(key)), ("adapter", "tenant", 192)
        )

    def test_l1_probe_version_skips_post_ttl_reprobe_until_tree_mutates(self):
        tree = types.SimpleNamespace(
            disable=False,
            version=1,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=640),
        )
        tree.waiting_l1_probe_version = lambda: tree.version
        reporter, _ = _make_reporter(
            types.SimpleNamespace(
                disaggregation_mode=DisaggregationMode.PREFILL,
                waiting_queue=[_FakeReq(1000)],
                chunked_req=None,
                tree_cache=tree,
            )
        )
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.time.monotonic",
            side_effect=[10.0, 20.0, 30.0],
        ):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 360))
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 360))
            self.assertEqual(tree.match_prefix_len_readonly.call_count, 1)
            tree.version = 2
            tree.match_prefix_len_readonly.return_value = 768
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 232))
            self.assertEqual(tree.match_prefix_len_readonly.call_count, 2)

    def test_reuses_waiting_device_readonly_prefix_probe_from_sort(self):
        tree = types.SimpleNamespace(
            disable=False,
            waiting_l1_probe_version=lambda: 5,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=512),
        )
        req = _FakeReq(1000)
        req.waiting_device_readonly_prefix_probe = (tree, 5, 1000, 0, None, None, 832)
        reporter, _ = _make_reporter(
            types.SimpleNamespace(
                disaggregation_mode=DisaggregationMode.PREFILL,
                waiting_queue=[req],
                chunked_req=None,
                tree_cache=tree,
            )
        )
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 168))
        tree.match_prefix_len_readonly.assert_not_called()

    def test_prefill_budget_caps_initial_burst_and_rotates_fairly(self):
        tree = types.SimpleNamespace(
            disable=False,
            waiting_l1_probe_version=lambda: 1,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=600),
        )
        scheduler = types.SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            waiting_queue=[_FakeReq(1000) for _ in range(10)],
            chunked_req=None,
            tree_cache=tree,
        )
        reporter, _ = _make_reporter(scheduler)
        reporter._waiting_prefix_probe_budget = 3
        for calls in [3, 6, 9, 10, 10]:
            self.assertEqual(
                reporter._compute_pending_tokens(), (0, 10000, 10000 - calls * 600)
            )
            self.assertEqual(tree.match_prefix_len_readonly.call_count, calls)
        scheduler.waiting_queue = []
        self.assertEqual(reporter._compute_pending_tokens(), (0, 0, 0))
        self.assertEqual(reporter._waiting_prefix_probe_cursor, 0)

    def test_cpu_prefix_observation_extends_l1_without_double_counting(self):
        cpu = Mock(return_value=800)
        tree = types.SimpleNamespace(
            disable=False,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=600),
            observed_cpu_prefix_end=cpu,
        )
        reporter, _ = _make_reporter(
            types.SimpleNamespace(
                disaggregation_mode=DisaggregationMode.PREFILL,
                waiting_queue=[_FakeReq(1000)],
                chunked_req=None,
                tree_cache=tree,
            )
        )
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 200))
        cpu.return_value = None
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 400))
        cpu.return_value = 2000
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 0))
        tree.disable = True
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 1000))

    def _l3_reporter(self, metrics=None):
        tree = types.SimpleNamespace(
            disable=False,
            swa_reprefill_tail_tokens=lambda: 0,
            match_prefix_len_readonly=Mock(return_value=200),
            observed_cpu_prefix_end=lambda req: 300,
            observed_ready_prefetch_end=Mock(return_value=400),
            observed_l3_prefix_end=Mock(return_value=900),
            flexkv_prefetch_window=types.SimpleNamespace(
                block_bytes=2560, tokens_per_block=256
            ),
            flexkv_connector=types.SimpleNamespace(
                get_recs_metrics=lambda: metrics or {}
            ),
        )
        reporter, _ = _make_reporter(
            types.SimpleNamespace(
                disaggregation_mode=DisaggregationMode.PREFILL,
                waiting_queue=[_FakeReq(1000)],
                chunked_req=None,
                tree_cache=tree,
            )
        )
        return reporter, tree

    def test_l3_opt_in_and_no_bandwidth_fallback(self):
        reporter, tree = self._l3_reporter()
        self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 700))
        tree.observed_ready_prefetch_end.assert_not_called()
        tree.observed_l3_prefix_end.assert_not_called()
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_METRICS_INCLUDE_L3_WAITING_HIT.get",
            return_value=True,
        ):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 100))
            tree.observed_l3_prefix_end.assert_called_with(
                reporter.scheduler.waiting_queue[0], local=True
            )
            tree.observed_l3_prefix_end.return_value = None
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 600))
            tree.observed_ready_prefetch_end.return_value = None
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 700))

    def test_l3_bandwidth_credit_uses_native_rate_and_backlog(self):
        metrics = {
            "scheduler_visible_bw_bps": 10000000,
            "native_bw_bps": 2000000,
        }
        reporter, _ = self._l3_reporter(metrics)
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_METRICS_INCLUDE_L3_WAITING_HIT.get",
            return_value=True,
        ):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 200))
            metrics.update(reserved_bytes=512 << 20, stall_ewma=0.5)
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 500))
            metrics["reserved_bytes"] = 1024 << 20
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 600))
            with patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_METRICS_L3_BW_WEIGHTED_WAITING.get",
                return_value=False,
            ):
                self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 100))

    def test_limited_prefetch_probe_does_not_underestimate_full_pending(self):
        reporter, tree = self._l3_reporter()
        req = reporter.scheduler.waiting_queue[0]
        tree.waiting_l1_probe_version = lambda: 1
        req._waiting_l1_prefix_probe = (0, 64, 10.0)
        req._waiting_l1_prefix_probe_version = (tree, 1)
        req._waiting_l1_prefix_probe_limit = 64
        with patch("time.monotonic", return_value=10.1):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 700))
        tree.match_prefix_len_readonly.assert_called_once()
        self.assertEqual(req._waiting_l1_prefix_probe_limit, 1000)

    def test_l3_owner_snapshot_avoids_getter(self):
        reporter, tree = self._l3_reporter()
        getter = Mock(side_effect=AssertionError("unexpected getter"))
        tree.flexkv_connector.get_recs_metrics = getter
        tree.flexkv_connector.is_queued_prefetch_leader = True
        tree.flexkv_connector._queued_prefetch = types.SimpleNamespace(
            state=types.SimpleNamespace(
                storage_metrics=types.SimpleNamespace(
                    scheduler_visible_bw_bps=2000000,
                    native_bw_bps=2000000,
                    reserved_bytes=0,
                    stall_ewma=0,
                )
            )
        )
        with patch(
            "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_METRICS_INCLUDE_L3_WAITING_HIT.get",
            return_value=True,
        ):
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 200))
        getter.assert_not_called()

    def test_embedding_override_and_force_miss_do_not_credit_any_tier(self):
        reporter, tree = self._l3_reporter()
        req = reporter.scheduler.waiting_queue[0]
        with (
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_METRICS_INCLUDE_L3_WAITING_HIT.get",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_RADIX_FORCE_MISS.get",
                return_value=False,
            ),
        ):
            req.positional_embed_overrides = object()
            self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 1000))
            req.positional_embed_overrides = None
            with patch(
                "sglang.srt.managers.scheduler_components.metrics_reporter.envs.SGLANG_RADIX_FORCE_MISS.get",
                return_value=True,
            ):
                self.assertEqual(reporter._compute_pending_tokens(), (0, 1000, 1000))
        tree.match_prefix_len_readonly.assert_not_called()
        tree.observed_ready_prefetch_end.assert_not_called()
        tree.observed_l3_prefix_end.assert_not_called()


class TestPrefillPendingRefresh(unittest.TestCase):
    def test_pp1_prefill_does_not_recompute_pending_before_dispatch(self):
        import ast
        from pathlib import Path

        path = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/managers/scheduler_components/metrics_reporter.py"
        )
        tree = ast.parse(path.read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "SchedulerMetricsReporter"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "report_prefill_stats"
        )
        assignment = next(
            n
            for n in ast.walk(method)
            if isinstance(n, ast.Assign)
            and isinstance(n.value, ast.Call)
            and isinstance(n.value.func, ast.Attribute)
            and n.value.func.attr == "_compute_pending_tokens"
        )
        guard = next(
            n
            for n in ast.walk(method)
            if isinstance(n, ast.If) and assignment in n.body
        )
        code = compile(ast.Module(body=[guard], type_ignores=[]), str(path), "exec")
        for mode in (
            DisaggregationMode.PREFILL,
            DisaggregationMode.NULL,
            DisaggregationMode.DECODE,
        ):
            for pp_size in (1, 2):
                reporter = types.SimpleNamespace(
                    scheduler=types.SimpleNamespace(disaggregation_mode=mode),
                    stats=types.SimpleNamespace(
                        prefill_pending_tokens=7,
                        num_waiting_tokens=8,
                        approximate_uncached_tokens_waiting=9,
                    ),
                    _compute_pending_tokens=Mock(return_value=(10, 20, 30)),
                )
                exec(
                    code,
                    {
                        "self": reporter,
                        "DisaggregationMode": DisaggregationMode,
                        "get_parallel": lambda: types.SimpleNamespace(pp_size=pp_size),
                    },
                )
                if mode == DisaggregationMode.PREFILL and pp_size == 1:
                    reporter._compute_pending_tokens.assert_not_called()
                    self.assertEqual(reporter.stats.prefill_pending_tokens, 7)
                else:
                    reporter._compute_pending_tokens.assert_called_once_with()
                    self.assertEqual(reporter.stats.prefill_pending_tokens, 10)


class TestPendingGaugeExport(unittest.TestCase):
    def test_real_collector_labels_values_and_drain(self):
        from functools import partial

        import prometheus_client

        from sglang.srt.runtime_context import get_context

        registry = prometheus_client.CollectorRegistry()
        with (
            get_context().override_server_args(
                model_path="dummy", enable_metrics=True, enable_mfu_metrics=False
            ) as server_args,
            patch.multiple(
                prometheus_client,
                **{
                    name: partial(getattr(prometheus_client, name), registry=registry)
                    for name in ("Gauge", "Counter", "Histogram", "Summary")
                },
            ),
        ):
            collector = SchedulerMetricsCollector(
                labels={"model_name": "model", "tp_rank": "0", "moe_ep_rank": 0},
                server_args=server_args,
            )
        collector.log_pending_tokens(20, 1000, 120)
        names = [
            "sglang:prefill_pending_tokens",
            "sglang:num_waiting_tokens",
            "sglang:approximate_uncached_tokens_waiting",
        ]
        labels = {"model_name": "model", "tp_rank": "0", "moe_ep_rank": "0"}
        self.assertEqual(
            [registry.get_sample_value(name, labels) for name in names], [20, 1000, 120]
        )
        text = prometheus_client.generate_latest(registry).decode()
        self.assertIn("sglang:approximate_uncached_tokens_waiting{", text)
        collector.log_pending_tokens(0, 0, 0)
        self.assertEqual(
            [registry.get_sample_value(name, labels) for name in names], [0, 0, 0]
        )


if __name__ == "__main__":
    unittest.main()
