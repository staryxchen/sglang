"""CPU-only provider -> pending calculation -> real Prometheus mmap tests.

Production leaf classes/methods are loaded from their AST to avoid importing
GPU/native initialization. Provider state is controlled; metric algorithms,
L1 traversal, CPU hint lookup, L3 lookup, Gauge writes and rendering are real.
"""

import ast
import dataclasses
import importlib.util
import json
import logging
import math
import sys
import tempfile
import time
import types
import unittest
from array import array
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from prometheus_client import Gauge

ROOT = Path(__file__).resolve().parents[4]
FLEXKV = ROOT.parent / "FlexKV"
FUTURE = ast.ImportFrom(
    module="__future__", names=[ast.alias(name="annotations")], level=0
)


def _load_nodes(path, namespace, class_name=None, methods=None, functions=()):
    tree = ast.parse(path.read_text())
    nodes = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions
    ]
    if class_name:
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name
        )
        if methods is not None:
            cls.bases = []
            cls.decorator_list = []
            cls.body = [
                n
                for n in cls.body
                if isinstance(n, ast.FunctionDef)
                and n.name in methods
                or isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id in methods for t in n.targets)
            ]
        nodes.append(cls)

    class LeafImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None if node.module == "sglang.srt.environ" else node

    module = LeafImports().visit(ast.Module(body=[FUTURE] + nodes, type_ignores=[]))
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


def _leaf(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestPendingMetricsPipeline(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.environment = patch.dict(
            "os.environ", PROMETHEUS_MULTIPROC_DIR=self.directory.name
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        # Gauge values select their mmap implementation when prometheus is imported.
        import prometheus_client.values

        self.values_patch = patch.object(
            prometheus_client.values,
            "ValueClass",
            prometheus_client.values.MultiProcessValue(),
        )
        self.values_patch.start()
        self.addCleanup(self.values_patch.stop)
        from prometheus_client import CollectorRegistry

        self.registry = CollectorRegistry()
        self.ns = {
            "array": array,
            "dataclasses": dataclasses,
            "json": json,
            "time": time,
            "math": math,
            "logger": logging.getLogger(__name__),
            "__name__": __name__,
            "DisaggregationMode": types.SimpleNamespace(
                NULL="null", PREFILL="prefill", DECODE="decode"
            ),
            "envs": types.SimpleNamespace(
                SGLANG_METRICS_INCLUDE_L3_WAITING_HIT=types.SimpleNamespace(
                    get=lambda: self.l3
                ),
                SGLANG_METRICS_L3_BW_WEIGHTED_WAITING=types.SimpleNamespace(
                    get=lambda: self.weighted
                ),
                SGLANG_RADIX_FORCE_MISS=types.SimpleNamespace(get=lambda: False),
            ),
            "profile_range": lambda *a, **k: nullcontext(),
            "NVTX_SCHEDULER_ENABLED": False,
        }
        srt = ROOT / "python/sglang/srt"
        _load_nodes(srt / "mem_cache/radix_cache.py", self.ns, "RadixKey")
        _load_nodes(
            srt / "mem_cache/radix_cache.py",
            self.ns,
            "RadixCache",
            {"match_prefix_len_readonly"},
        )
        _load_nodes(
            srt / "mem_cache/base_prefix_cache.py", self.ns, "CacheRequestHandle"
        )
        _load_nodes(
            srt / "managers/flexkv_cpu_prefix_probe.py", self.ns, "FlexKVCpuPrefixProbe"
        )
        _load_nodes(
            srt / "mem_cache/storage/flexkv/flexkv_cache_lifecycle.py",
            self.ns,
            "FlexKVCacheLifecycleMixin",
            {
                "observed_cpu_prefix_end",
                "observed_ready_prefetch_end",
                "observed_l3_prefix_end",
            },
            functions=("_request_key",),
        )
        _load_nodes(
            FLEXKV / "flexkv/integration/sglang/connector.py",
            self.ns,
            "FlexKVConnector",
            {
                "_snapshot_l3_prefix_end",
                "observed_l3_prefix_end",
                "_cache_prefetch_storage_metrics",
                "get_recs_metrics",
                "is_prefetch_leader",
            },
        )
        _load_nodes(
            srt / "managers/scheduler_components/metrics_reporter.py",
            self.ns,
            "SchedulerMetricsReporter",
            {
                "_WAITING_PREFIX_PROBE_TTL_S",
                "_l1_probe_version",
                "_resolve_waiting_l1_matched_tokens",
                "_compute_pending_tokens",
                "report_pending_tokens",
            },
        )
        key = self.ns["RadixKey"]
        self.handle = self.ns["CacheRequestHandle"]("request", 0)
        self.rid = self.ns["_request_key"](self.handle)
        self.req = types.SimpleNamespace(
            origin_input_ids=array("q", range(1000)),
            output_ids=[],
            session=None,
            positional_embed_overrides=None,
            extra_key=None,
            cache_salt=None,
            rid=self.handle.rid,
            cache_request_handle=self.handle,
            num_matched_prefix_tokens=0,
        )
        self.tree = self.ns["RadixCache"]()
        self.tree.disable = self.tree.is_eagle = False
        self.tree.page_size = 1
        self.tree.root_node = types.SimpleNamespace(children={})
        self.leaf = types.SimpleNamespace(
            key=key(array("q", range(200))), children={}, evicted=False
        )
        self.tree.root_node.children[0] = self.leaf
        self.version = 1
        self.connector = self.ns["FlexKVConnector"]()
        self.connector._sync_ctx = types.SimpleNamespace(is_sync_leader=True)
        self.connector._chunked_prefetch = True
        self.connector._prefetch_sessions = {}
        self.connector._prefetch_loaded_spans = {}
        self.connector._prefetch_storage_metrics = {}
        self.cpu = self.ns["FlexKVCpuPrefixProbe"](self.connector, 24, 10000, 0.5)
        self.cache = self.ns["FlexKVCacheLifecycleMixin"]()
        self.cache.disable = False
        self.cache.page_size = 1
        self.cache.swa_reprefill_tail_tokens = lambda: 0
        self.cache.waiting_l1_probe_version = lambda: self.version
        self.cache.match_prefix_len_readonly = Mock(
            wraps=self.tree.match_prefix_len_readonly
        )
        self.cache.flexkv_connector = self.connector
        self.cache.cpu_prefix_probe = self.cpu
        self.cache.flexkv_prefetch_window = types.SimpleNamespace(
            block_bytes=2560, tokens_per_block=256, queued=False
        )
        self.reporter = self.ns["SchedulerMetricsReporter"]()
        self.reporter.scheduler = types.SimpleNamespace(
            disaggregation_mode="prefill",
            waiting_queue=[self.req],
            tree_cache=self.cache,
            chunked_req=types.SimpleNamespace(
                origin_input_ids=range(100), prefix_len=40, extend_end=80
            ),
        )
        self.reporter._waiting_prefix_probe_budget = 24
        self.reporter._waiting_prefix_probe_cursor = 0
        self.reporter.current_scheduler_metrics_enabled = True
        self.reporter.stats = types.SimpleNamespace(
            prefill_pending_tokens=0,
            num_waiting_tokens=0,
            approximate_uncached_tokens_waiting=0,
        )
        self.l3 = self.weighted = False
        self._collector(srt)
        exposition = _leaf(
            srt / "observability/metrics_exposition.py", "pipeline_exposition"
        )
        self.renderer = exposition.MultiProcessExposition(self.directory.name)

    def _collector(self, srt):
        path = srt / "observability/metrics_collector.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "SchedulerMetricsCollector"
        )
        init = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        fields = {
            "prefill_pending_tokens",
            "num_waiting_tokens",
            "approximate_uncached_tokens_waiting",
        }
        assignments = [
            n
            for n in init.body
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr in fields for t in n.targets
            )
        ]
        self.assertEqual(len(assignments), 3)
        namespace = dict(
            self.ns, Gauge=lambda *a, **k: Gauge(*a, **dict(k, registry=self.registry))
        )
        _load_nodes(
            path,
            namespace,
            "SchedulerMetricsCollector",
            {"_log_gauge", "log_pending_tokens"},
        )
        collector = namespace["SchedulerMetricsCollector"]()
        collector.labels = {"model_name": "pipeline", "tp_rank": "0"}
        exec(
            compile(
                ast.fix_missing_locations(
                    ast.Module(body=assignments, type_ignores=[])
                ),
                str(path),
                "exec",
            ),
            dict(namespace, self=collector, labels=collector.labels),
        )
        self.reporter.metrics_collector = collector

    def _assert_export(self, waiting, raw=1000, chunked=20):
        self.reporter.report_pending_tokens()
        lines = [
            line
            for line in self.renderer.render().decode().splitlines()
            if line.startswith("sglang:")
        ]
        values = {
            line.split("{", 1)[0]: float(line.rsplit(" ", 1)[1]) for line in lines
        }
        self.assertEqual(values["sglang:num_waiting_tokens"], raw)
        self.assertEqual(values["sglang:prefill_pending_tokens"], chunked)
        self.assertEqual(values["sglang:approximate_uncached_tokens_waiting"], waiting)
        self.assertEqual(
            values["sglang:approximate_uncached_tokens_waiting"]
            + values["sglang:prefill_pending_tokens"],
            waiting + chunked,
        )

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("torch", "fastapi", "httpx")),
        "HTTP tests need torch, FastAPI and httpx",
    )
    def test_observed_tiers_and_drain_are_scraped_from_metrics_route(self):
        from unittest.mock import AsyncMock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from sglang.srt.utils.common import add_prometheus_middleware

        app = FastAPI()
        add_prometheus_middleware(app)
        with patch(
            "sglang.srt.utils.common.fetch_mooncake_metrics",
            new=AsyncMock(return_value=""),
        ), TestClient(app) as client:
            for tier, expected in ((1, 800), (2, 700), (3, 600), (0, 0)):
                if tier == 2:
                    self.cpu.hints[self.rid] = (1000, 300)
                elif tier == 3:
                    self.l3 = True
                    self.connector._prefetch_loaded_spans[self.rid] = ((300, 400),)
                elif tier == 0:
                    self.reporter.scheduler.waiting_queue.clear()
                    self.reporter.scheduler.chunked_req = None
                self.reporter.report_pending_tokens()
                response = client.get("/metrics", headers={"Accept-Encoding": "identity"})
                self.assertEqual(response.status_code, 200)
                values = {
                    line.split("{", 1)[0]: float(line.rsplit(" ", 1)[1])
                    for line in response.text.splitlines()
                    if line.startswith("sglang:")
                }
                self.assertEqual(values["sglang:approximate_uncached_tokens_waiting"], expected)
                self.assertEqual(values["sglang:prefill_pending_tokens"], 20 if tier else 0)
                self.assertEqual(values["sglang:num_waiting_tokens"], 1000 if tier else 0)

    def test_l1_l2_l3_and_pressure_change_the_exported_pending_value(self):
        self._assert_export(800)
        self.cpu.hints[self.rid] = (1000, 300)
        self._assert_export(700)
        self.l3 = True
        self.connector._prefetch_loaded_spans[self.rid] = ((300, 400),)
        self._assert_export(600)
        snapshot = types.SimpleNamespace(
            lease_valid=True,
            terminal=False,
            error=None,
            stop_reason=None,
            l3_loaded_spans=(),
            planned_start_token=400,
            planned_end_token=900,
        )
        self.connector._prefetch_sessions[self.rid] = {"progress": snapshot}
        self._assert_export(100)
        self.connector._cache_prefetch_storage_metrics(
            dict(
                scheduler_visible_bw_bps=10000000,
                native_bw_bps=2000000,
                reserved_bytes=0,
                stall_ewma=0,
            )
        )
        self.weighted = True
        self._assert_export(200)
        self.connector._cache_prefetch_storage_metrics(
            dict(
                scheduler_visible_bw_bps=10000000,
                native_bw_bps=2000000,
                reserved_bytes=512 << 20,
                stall_ewma=0.5,
            )
        )
        self._assert_export(500)
        self.l3 = False
        self._assert_export(700)
        self.reporter.scheduler.waiting_queue.clear()
        self.reporter.scheduler.chunked_req = None
        self._assert_export(0, raw=0, chunked=0)
        self.cache.match_prefix_len_readonly.assert_called_once()

    def test_l3_lease_loss_terminal_and_bypass_are_visible(self):
        self.l3 = True
        snapshot = types.SimpleNamespace(
            lease_valid=True,
            terminal=False,
            error=None,
            stop_reason="complete",
            l3_loaded_spans=((200, 400),),
            planned_start_token=200,
            planned_end_token=900,
        )
        self.connector._prefetch_sessions[self.rid] = {"progress": snapshot}
        self._assert_export(100)
        snapshot.lease_valid = False
        self._assert_export(800)
        snapshot.lease_valid = True
        snapshot.terminal = True
        self._assert_export(600)
        self.req.positional_embed_overrides = object()
        self._assert_export(1000)
        self.reporter.scheduler.disaggregation_mode = "decode"
        self._assert_export(0, raw=0, chunked=0)

    def test_unified_hicache_ready_and_inflight_l3_are_exported(self):
        _load_nodes(
            ROOT / "python/sglang/srt/mem_cache/unified_radix_cache.py",
            self.ns,
            "UnifiedRadixCache",
            {"observed_ready_prefetch_end", "observed_l3_prefix_end"},
        )
        cache = self.ns["UnifiedRadixCache"]()
        cache.disable = False
        cache.swa_reprefill_tail_tokens = lambda: 0
        cache.match_prefix_len_readonly = self.cache.match_prefix_len_readonly
        cache.waiting_l1_probe_version = lambda: self.version
        cache.prefetch_loaded_tokens_by_reqid = {self.handle: 200}
        cache.prefetch_loaded_storage_start_by_reqid = {self.handle: 200}
        cache.ongoing_prefetch = {}
        cache.cache_controller = types.SimpleNamespace(pp_prefetch_states={})
        self.reporter.scheduler.tree_cache = cache
        self.l3 = True
        self._assert_export(600)
        cache.ongoing_prefetch[self.handle] = types.SimpleNamespace(
            operation=types.SimpleNamespace(storage_start=400, storage_hit_count=400)
        )
        self._assert_export(200)
        cache.ongoing_prefetch.clear()
        cache.cache_controller.pp_prefetch_states[self.handle.rid] = (
            types.SimpleNamespace(
                release_requested=False,
                consumed=False,
                ticket=types.SimpleNamespace(
                    matched_prefix_tokens=range(400), storage_hit_count=500
                ),
            )
        )
        self._assert_export(100)
        cache.cache_controller.pp_prefetch_states[self.handle.rid].consumed = True
        self._assert_export(600)

    def test_rust_adapter_version_invalidation_covers_all_mutation_entries(self):
        path = ROOT / "python/sglang/srt/mem_cache/rust_tree_core/adapter.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "RustUnifiedTreeCore"
        )
        methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        names = {
            "reset",
            "attach_swa_window",
            "dec_window_lock_only",
            "dec_swa_lock_only",
            "evict_device_next_node",
            "finish_mamba_state_eviction",
            "finish_swa_state_eviction",
            "evict_device_leaf",
            "demote",
            "begin_insert",
            "resume_insert",
            "drive_host_eviction",
            "evict_excess_path_states",
            "insert_host",
            "commit_load_back",
            "drop_subtree_no_host",
            "set_component_device_value",
        }
        for name in names:
            with self.subTest(name=name):
                bumps = [
                    n
                    for n in methods[name].body
                    if isinstance(n, ast.AugAssign)
                    and isinstance(n.target, ast.Attribute)
                    and n.target.attr == "_l1_structure_version"
                ]
                self.assertEqual(len(bumps), 1)
                core = types.SimpleNamespace(_l1_structure_version=10)
                exec(
                    compile(ast.Module(body=bumps, type_ignores=[]), str(path), "exec"),
                    {"self": core},
                )
                self.assertEqual(core._l1_structure_version, 11)
        self.assertFalse(
            any(
                isinstance(n, ast.AugAssign)
                for n in ast.walk(methods["match_prefix_len_readonly"])
            )
        )
        guard = next(
            n for n in methods["commit_hicache_transfers"].body if isinstance(n, ast.If)
        )
        phases = types.SimpleNamespace(LOAD_BACK="load", PREFETCH="prefetch")
        components = types.SimpleNamespace(SWA="swa")
        for phase, xfers, expected in [
            ("load", {}, 11),
            ("prefetch", {"swa": []}, 11),
            ("prefetch", {"mamba": []}, 10),
            ("backup", {}, 10),
        ]:
            core = types.SimpleNamespace(_l1_structure_version=10)
            exec(
                compile(ast.Module(body=[guard], type_ignores=[]), str(path), "exec"),
                {
                    "self": core,
                    "phase": phase,
                    "comp_xfers": xfers,
                    "CacheTransferPhase": phases,
                    "ComponentType": components,
                },
            )
            self.assertEqual(core._l1_structure_version, expected)

    def test_rust_match_split_signal_and_legacy_exception_fallback(self):
        path = ROOT / "python/sglang/srt/mem_cache/rust_tree_core/adapter.py"
        namespace = {
            "_radix_key_buffer": lambda key: key.token_ids,
            "_match_result_from_binding": lambda result: result,
        }
        _load_nodes(path, namespace, "RustUnifiedTreeCore", {"match_prefix"})
        core = namespace["RustUnifiedTreeCore"]()
        core._l1_structure_version = 10
        core._bindings = types.SimpleNamespace(
            MatchParamsBinding=lambda **kwargs: types.SimpleNamespace(**kwargs)
        )
        core._binding = types.SimpleNamespace(match_prefix=Mock())
        params = types.SimpleNamespace(key=types.SimpleNamespace(
            token_ids=array("q", [1, 2]), extra_key=None, cache_salt=None,
        ))
        for result, expected in [
            (types.SimpleNamespace(did_split=False), 10),
            (types.SimpleNamespace(did_split=True), 11),
            (types.SimpleNamespace(), 12),
        ]:
            core._binding.match_prefix.return_value = result
            self.assertIs(core.match_prefix(params), result)
            self.assertEqual(core._l1_structure_version, expected)
        core._binding.match_prefix.side_effect = RuntimeError("partial mutation")
        with self.assertRaisesRegex(RuntimeError, "partial mutation"):
            core.match_prefix(params)
        self.assertEqual(core._l1_structure_version, 13)

    def test_stable_version_avoids_post_ttl_tree_probe(self):
        with patch("time.monotonic", return_value=10):
            self._assert_export(800)
        with patch("time.monotonic", return_value=20):
            self._assert_export(800)
        self.cache.match_prefix_len_readonly.assert_called_once()
        self.leaf.key = self.ns["RadixKey"](array("q", range(600)))
        self.version += 1
        with patch("time.monotonic", return_value=20.1):
            self._assert_export(400)
        self.assertEqual(self.cache.match_prefix_len_readonly.call_count, 2)
        self.leaf.key = self.ns["RadixKey"](array("q", range(100)))
        self.version += 1
        with patch("time.monotonic", return_value=20.2):
            self._assert_export(900)
        self.assertEqual(self.cache.match_prefix_len_readonly.call_count, 3)
        self.reporter.current_scheduler_metrics_enabled = False
        self.reporter.report_pending_tokens()
        self.assertEqual(self.cache.match_prefix_len_readonly.call_count, 3)


if __name__ == "__main__":
    unittest.main()
