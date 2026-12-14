"""Overlap prefill must not commit batches that storage prefetch left stunted.

Overlap scheduling builds the next prefill while a forward is still in flight,
outrunning storage prefetch: the attempt passes over most of the queue and
leaves much of its token budget unused. Yielding that step lets the in-flight
forward -- which the skipped requests become ready inside of -- carry the
device instead, and an empty ``result_queue`` bounds the wait.
"""

import os
import unittest
from collections import deque
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

CHUNK = 32768
# Starvation is measured against this; below it a batch is close enough to full.
THRESHOLD = CHUNK // 4


def _scheduler(
    *,
    starved_tokens=0,
    chunked_req=None,
    inflight_batches=1,
):
    s = object.__new__(Scheduler)
    s._prefetch_starved_tokens = starved_tokens
    s.chunked_req = chunked_req
    s.chunked_prefill_size = CHUNK
    s.result_queue = deque((object(), object()) for _ in range(inflight_batches))
    return s


class TestPrefillPrefetchYieldSwitch(CustomTestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_ENABLE_PREFILL_PREFETCH_YIELD", None)
            self.assertFalse(envs.SGLANG_ENABLE_PREFILL_PREFETCH_YIELD.get())
            s = _scheduler(starved_tokens=CHUNK)
            self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_explicitly_disabled_ignores_starvation(self):
        with patch.dict(os.environ, {"SGLANG_ENABLE_PREFILL_PREFETCH_YIELD": "0"}):
            for starved_tokens in (0, THRESHOLD, CHUNK, CHUNK * 2):
                with self.subTest(starved_tokens=starved_tokens):
                    s = _scheduler(starved_tokens=starved_tokens)
                    self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_disabled_short_circuits_yield_conditions(self):
        with patch.dict(os.environ, {"SGLANG_ENABLE_PREFILL_PREFETCH_YIELD": "0"}):
            s = object.__new__(Scheduler)
            self.assertFalse(s.should_yield_to_storage_prefetch())


class TestShouldYieldToStoragePrefetch(CustomTestCase):
    def setUp(self):
        super().setUp()
        env_patch = patch.dict(
            os.environ, {"SGLANG_ENABLE_PREFILL_PREFETCH_YIELD": "1"}
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_yields_when_prefetch_wasted_a_quarter_of_the_budget(self):
        s = _scheduler(starved_tokens=THRESHOLD)
        self.assertTrue(s.should_yield_to_storage_prefetch())

    def test_commits_a_nearly_full_batch(self):
        # Waiting a whole forward to recover a sliver is not worth a step.
        s = _scheduler(starved_tokens=THRESHOLD - 1)
        self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_no_yield_when_prefetch_kept_up(self):
        s = _scheduler(starved_tokens=0)
        self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_no_yield_without_an_in_flight_batch(self):
        # Nothing occupies the device, so yielding would idle the GPU. This is
        # also what bounds the wait: yielding drains result_queue, and the empty
        # queue then forces a batch regardless of prefetch.
        s = _scheduler(starved_tokens=CHUNK, inflight_batches=0)
        self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_chunked_request_never_yields(self):
        # It holds reserved slots that must keep moving.
        s = _scheduler(starved_tokens=CHUNK, chunked_req=object())
        self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_non_overlap_loops_never_yield(self):
        # They leave result_queue empty, so the guard above covers them: a
        # scheduler that never runs ahead of its forward cannot be starved.
        s = _scheduler(starved_tokens=CHUNK, inflight_batches=0)
        self.assertFalse(s.should_yield_to_storage_prefetch())

    def test_non_chunked_prefill_never_yields(self):
        for inflight_batches in (0, 1):
            with self.subTest(inflight_batches=inflight_batches):
                s = _scheduler(
                    starved_tokens=CHUNK, inflight_batches=inflight_batches
                )
                s.chunked_prefill_size = None
                self.assertFalse(s.should_yield_to_storage_prefetch())


if __name__ == "__main__":
    unittest.main()
