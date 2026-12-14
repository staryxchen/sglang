"""Unit tests for metrics_exposition.py — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import multiprocessing as mp
import os
import tempfile
import unittest
from unittest.mock import patch


def _write_metrics(rank: int):
    # Runs in a fresh spawned process with PROMETHEUS_MULTIPROC_DIR inherited.
    from prometheus_client import Counter, Gauge, Histogram

    labels = {"tp_rank": str(rank), "model_name": 'm"x\\y\nz'}
    Counter("t:reqs", "Requests.\nTwo lines", labels.keys()).labels(**labels).inc(
        rank + 1
    )
    h = Histogram("t:lat", "Latency.", labels.keys(), buckets=[0.1, 1.0, 10.0])
    for v in (0.05, 0.5, 5.0, 50.0)[: rank + 2]:
        h.labels(**labels).observe(v)
    h.labels(tp_rank="shared", model_name="m").observe(rank)
    for mode in ("all", "livesum", "mostrecent", "min", "max"):
        Gauge(f"t:g_{mode}", mode, ["k"], multiprocess_mode=mode).labels(k="v").set(
            rank * 10 + 1
        )
    # Never set: dropped by mostrecent merging, like prometheus_client does.
    Gauge("t:g_unset", "unset", ["k"], multiprocess_mode="mostrecent").labels(k="v")


class TestMultiProcessExposition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path = cls._tmp.name
        old = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        os.environ["PROMETHEUS_MULTIPROC_DIR"] = cls.path
        try:
            ctx = mp.get_context("spawn")
            procs = [ctx.Process(target=_write_metrics, args=(r,)) for r in range(3)]
            for p in procs:
                p.start()
            for p in procs:
                p.join()
                assert p.exitcode == 0
        finally:
            if old is None:
                del os.environ["PROMETHEUS_MULTIPROC_DIR"]
            else:
                os.environ["PROMETHEUS_MULTIPROC_DIR"] = old

        from prometheus_client import multiprocess

        multiprocess.mark_process_dead(procs[0].pid, cls.path)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _reference(self, names=None) -> bytes:
        from prometheus_client import (
            CollectorRegistry,
            generate_latest,
            multiprocess,
        )

        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry, path=self.path)
        if names is None:
            return generate_latest(registry)

        # MultiProcessCollector has describe() == [], so CollectorRegistry.restricted_registry
        # returns nothing directly. Apply Metric._restricted_metric per collected family,
        # matching prometheus_client's official RestrictedRegistry sample-selection semantics.
        name_set = set(names)

        class _RestrictedMultiProcess:
            def collect(self):
                for metric in registry.collect():
                    restricted = metric._restricted_metric(name_set)
                    if restricted is not None:
                        yield restricted

        return generate_latest(_RestrictedMultiProcess())

    def test_matches_generate_latest(self):
        from sglang.srt.observability.metrics_exposition import (
            MultiProcessExposition,
        )

        exposition = MultiProcessExposition(self.path)
        expected = sorted(self._reference().splitlines())
        # Second render exercises the per-key cache.
        for _ in range(2):
            self.assertEqual(sorted(exposition.render().splitlines()), expected)

    def test_name_filtering_matches_restricted_registry(self):
        from sglang.srt.observability.metrics_exposition import (
            MultiProcessExposition,
        )

        exposition = MultiProcessExposition(self.path)
        cases = [
            ["t:g_mostrecent"],
            ["t:reqs_total"],
            ["t:reqs"],
            ["t:lat_bucket"],
            ["t:lat_sum"],
            ["t:lat_count"],
            ["t:lat_bucket", "t:lat_count"],
            ["t:lat"],
            ["t:g_mostrecent", "t:reqs_total", "t:lat_sum"],
            ["nonexistent"],
            [],
        ]
        for names in cases:
            with self.subTest(names=names):
                self.assertEqual(
                    sorted(exposition.render(names=names).splitlines()),
                    sorted(self._reference(names=names).splitlines()),
                )

    def test_http_route(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang.srt.utils.common import add_prometheus_middleware

        with patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.path}):
            app = FastAPI()
            add_prometheus_middleware(app)

        client = TestClient(app)
        resp = client.get(
            "/metrics",
            headers={"Accept-Encoding": "br, GZIP;q=0.5"},
            follow_redirects=False,
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers["content-encoding"], "gzip")
        self.assertEqual(resp.headers["vary"], "Accept-Encoding")
        self.assertTrue(resp.headers["content-type"].startswith("text/plain"))
        self.assertEqual(
            sorted(resp.content.splitlines()), sorted(self._reference().splitlines())
        )

        for encoding in ("identity", "gzip;q=0, *;q=1", "xgzip"):
            with self.subTest(encoding=encoding):
                raw = client.get("/metrics", headers={"Accept-Encoding": encoding})
                self.assertNotIn("content-encoding", raw.headers)
                self.assertEqual(raw.headers["vary"], "Accept-Encoding")
                self.assertIn(b"t:reqs_total", raw.content)

    def test_http_route_name_filter(self):
        from urllib.parse import urlencode

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang.srt.utils.common import add_prometheus_middleware

        with patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.path}):
            app = FastAPI()
            add_prometheus_middleware(app)

        client = TestClient(app)

        for names in (
            ["t:g_mostrecent"],
            ["t:reqs_total", "t:lat_count"],
            ["t:lat_bucket"],
            ["nonexistent"],
        ):
            qs = urlencode([("name[]", n) for n in names])
            resp = client.get(
                f"/metrics?{qs}", headers={"Accept-Encoding": "identity"}
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                sorted(resp.content.splitlines()),
                sorted(self._reference(names=names).splitlines()),
            )

        empty_resp = client.get(
            "/metrics?name[]=", headers={"Accept-Encoding": "identity"}
        )
        self.assertEqual(empty_resp.status_code, 200)
        self.assertEqual(empty_resp.content, b"")

    def test_directory_isolation_across_launches(self):
        from sglang.srt.utils import common

        with (
            tempfile.TemporaryDirectory() as parent,
            patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": parent}),
            patch.object(common, "prometheus_multiproc_dir", None),
        ):
            common.set_prometheus_multiproc_dir()
            first = os.environ["PROMETHEUS_MULTIPROC_DIR"]
            self.assertEqual(os.path.dirname(first), parent)
            common.set_prometheus_multiproc_dir()
            second = os.environ["PROMETHEUS_MULTIPROC_DIR"]
            self.assertNotEqual(second, first)
            self.assertEqual(os.path.dirname(second), parent)
            self.assertTrue(os.path.isdir(second))

    def test_combined_mooncake_scrape(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from sglang.srt.utils import common

        mooncake = (
            "# TYPE mooncake_latency histogram\n"
            'mooncake_latency_bucket{tp_rank="0",le="1"} 2\n'
            "mooncake_latency_count 2\n"
        )
        app = FastAPI()
        model_name = 'm"x\\y\nz'
        escaped_model_name = br'm\"x\\y\nz'
        with patch.dict(os.environ, {"PROMETHEUS_MULTIPROC_DIR": self.path}):
            common.add_prometheus_middleware(app, model_name=model_name, tp_size=1)
        with (
            TestClient(app) as client,
            patch.object(common, "fetch_mooncake_metrics", return_value=mooncake),
        ):
            full = client.get("/metrics", headers={"Accept-Encoding": "gzip"})
            self.assertEqual(full.headers["content-encoding"], "gzip")
            self.assertIn(b"t:reqs_total", full.content)
            self.assertIn(
                b'mooncake_latency_count{model_name="' + escaped_model_name + b'"} 2',
                full.content,
            )

            selected = ["mooncake_latency_bucket", "t:reqs_total"]
            resp = client.get("/metrics", params={"name[]": selected})
            self.assertEqual(
                sorted(resp.content.splitlines()),
                sorted(
                    self._reference(names=["t:reqs_total"]).splitlines()
                    + [
                        b"# TYPE mooncake_latency histogram",
                        b'mooncake_latency_bucket{model_name="'
                        + escaped_model_name
                        + b'",tp_rank="0",le="1"} 2',
                    ]
                ),
            )


if __name__ == "__main__":
    unittest.main()
