"""Early-send must not read pages an unresolved forward is still writing.

Under overlap scheduling ``process_prefill_chunk`` checkpoints the chunked
request at the top of the next scheduling step, so its pages become matchable
while the forward that fills them is still in flight. Early-send excludes them
by clamping its range against the fence carried on the in-flight batches, which
keeps the transfer worker free of blocking waits.
"""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

PAGE_SIZE = 64


def _req(prefix_len, host_hit_length=0, start_send_idx=0, pending_bootstrap=False):
    return SimpleNamespace(
        rid="r",
        prefix_len=prefix_len,
        host_hit_length=host_hit_length,
        start_send_idx=start_send_idx,
        pending_bootstrap=pending_bootstrap,
        early_send_prefix_end=None,
        disagg_kv_sender=SimpleNamespace(),
    )


def _batch(chunked_req=None, early_send_fence=None):
    return SimpleNamespace(chunked_req=chunked_req, early_send_fence=early_send_fence)


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(
        self,
        *,
        enable_overlap=True,
        enable_staging=False,
        early_send_fence_available=True,
        inflight_fences=(),
    ):
        self.enable_overlap = enable_overlap
        self.enable_staging = enable_staging
        self.early_send_fence_available = early_send_fence_available
        self.result_queue = deque(
            (_batch(early_send_fence=fence), object()) for fence in inflight_fences
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=PAGE_SIZE)
        self.forward_stream = object()
        self.send_kv_chunk = MagicMock()

    def sent_end_idx(self):
        if not self.send_kv_chunk.call_args_list:
            return None
        return self.send_kv_chunk.call_args.kwargs["end_idx"]

    def recorded_event(self, req):
        return getattr(req.disagg_kv_sender, "_early_send_wait_event", None)


class TestEarlySendFenceSnapshot(CustomTestCase):
    def test_batch_without_chunked_req_publishes_nothing_early(self):
        # Every other request reaches the prefix cache from
        # process_batch_result, which synchronizes on the copy event first.
        scheduler = _Scheduler()
        self.assertIsNone(scheduler.early_send_fence_for_batch(_batch()))

    def test_fence_excludes_the_restore_tail_and_the_computed_suffix(self):
        scheduler = _Scheduler()
        batch = _batch(chunked_req=_req(prefix_len=1024, host_hit_length=256))
        self.assertEqual(scheduler.early_send_fence_for_batch(batch), 768)

    def test_fence_is_never_negative(self):
        scheduler = _Scheduler()
        batch = _batch(chunked_req=_req(prefix_len=128, host_hit_length=512))
        self.assertEqual(scheduler.early_send_fence_for_batch(batch), 0)

    def test_pending_fence_is_the_minimum_of_the_unresolved_batches(self):
        scheduler = _Scheduler(inflight_fences=(1024, None, 512))
        self.assertEqual(scheduler.pending_early_send_fence(), 512)

    def test_pending_fence_is_none_without_unresolved_writers(self):
        self.assertIsNone(_Scheduler().pending_early_send_fence())
        self.assertIsNone(
            _Scheduler(inflight_fences=(None, None)).pending_early_send_fence()
        )


class TestEarlySendClamping(CustomTestCase):
    def test_sends_whole_prefix_when_nothing_is_in_flight(self):
        scheduler = _Scheduler(inflight_fences=())
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 1024)
        self.assertIsNone(scheduler.recorded_event(req))

    def test_clamps_to_the_fence_without_blocking_the_transfer_worker(self):
        scheduler = _Scheduler(inflight_fences=(512,))
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 512)
        self.assertIsNone(scheduler.recorded_event(req))

    def test_clamp_is_page_aligned_so_start_send_idx_stays_exact(self):
        scheduler = _Scheduler(inflight_fences=(520,))
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 512)

    def test_prefix_below_the_fence_is_untouched(self):
        scheduler = _Scheduler(inflight_fences=(1024,))
        req = _req(prefix_len=512)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 512)

    def test_chunked_request_continuation_is_left_to_the_result_handler(self):
        # The chunk the in-flight forward is computing was already published,
        # so the request's own live prefix covers it. Clamping drops the send
        # entirely; process_batch_result sends it after synchronizing.
        scheduler = _Scheduler(inflight_fences=(512,))
        req = _req(prefix_len=1024, start_send_idx=512)

        scheduler.maybe_send_cached_prefix_chunk(req)

        scheduler.send_kv_chunk.assert_not_called()
        self.assertIsNone(scheduler.recorded_event(req))

    def test_restore_tail_stays_excluded_under_clamping(self):
        scheduler = _Scheduler(inflight_fences=(1024,))
        req = _req(prefix_len=1024, host_hit_length=256)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 768)

    def test_unaligned_prefix_skips_the_optimization_as_before(self):
        scheduler = _Scheduler(inflight_fences=(1024,))
        req = _req(prefix_len=1000)

        scheduler.maybe_send_cached_prefix_chunk(req)

        scheduler.send_kv_chunk.assert_not_called()

    def test_pending_bootstrap_is_still_skipped(self):
        scheduler = _Scheduler(inflight_fences=())
        req = _req(prefix_len=1024, pending_bootstrap=True)

        scheduler.maybe_send_cached_prefix_chunk(req)

        scheduler.send_kv_chunk.assert_not_called()


class TestEarlySendEventFallback(CustomTestCase):
    def test_non_overlap_neither_clamps_nor_records_an_event(self):
        # The scheduler never runs ahead of the forward, so the pages are
        # already at rest by the time run_batch is reached.
        scheduler = _Scheduler(enable_overlap=False, inflight_fences=(512,))
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 1024)
        self.assertIsNone(scheduler.recorded_event(req))

    @patch("torch.cuda.Event")
    def test_untracked_event_loop_keeps_the_transfer_side_wait(self, event_cls):
        # Loops that track their in-flight batches outside result_queue cannot
        # be clamped against, so they must keep the worker-side event.
        scheduler = _Scheduler(early_send_fence_available=False)
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        self.assertEqual(scheduler.sent_end_idx(), 1024)
        self.assertIs(scheduler.recorded_event(req), event_cls.return_value)
        event_cls.return_value.record.assert_called_once_with(scheduler.forward_stream)

    @patch("torch.cuda.Event")
    def test_staging_keeps_the_event_so_its_boundary_stays_stable(self, event_cls):
        scheduler = _Scheduler(enable_staging=True, inflight_fences=(512,))
        req = _req(prefix_len=1024)

        scheduler.maybe_send_cached_prefix_chunk(req)

        # Snapshotted boundary, unclamped: staging addresses chunks positionally
        # against a uniform grid, so the boundary must not move between batches.
        self.assertEqual(req.early_send_prefix_end, 1024)
        self.assertEqual(scheduler.sent_end_idx(), 1024)
        self.assertIs(scheduler.recorded_event(req), event_cls.return_value)


if __name__ == "__main__":
    unittest.main()
