import unittest
from array import array
from collections import deque
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch
from weakref import WeakKeyDictionary

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.io_struct import (
    AbortReq,
    ContinueGenerationReqInput,
    PauseGenerationReqInput,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="stage-b-test-cpu-intel")


class _PendingCopy:
    def __init__(self):
        self.done = False

    def synchronize(self):
        self.done = True


def _all_reduce_with_peer(ops, peer_queue_sizes, peer_pending):
    # One simulated peer rank: its (write, backup) ack counts before the drain and
    # its pending flag after it.
    def all_reduce(tensor, op, group):
        ops.append(op)
        if op == torch.distributed.ReduceOp.MIN:
            torch.minimum(
                tensor, torch.tensor(peer_queue_sizes, dtype=tensor.dtype), out=tensor
            )
        else:
            tensor.clamp_(min=peer_pending)

    return all_reduce


class TestSchedulerPauseGeneration(CustomTestCase):
    def setUp(self):
        # The scheduler runs after its process publishes; retraction reads the
        # disaggregation and schedule bags rather than the record it is handed.
        from sglang.srt.server_args import ServerArgs

        super().setUp()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def _new_scheduler(self) -> Scheduler:
        scheduler = Scheduler.__new__(Scheduler)
        scheduler._engine_paused = False
        scheduler.enable_overlap = False
        scheduler.enable_skip_finishing_decode = False
        scheduler.enable_overlap_mlx = False
        scheduler.last_batch = None
        scheduler.cur_batch_for_debug = None
        scheduler.chunked_req = None
        scheduler.running_batch = MagicMock()
        scheduler.running_batch.reqs = []
        scheduler.running_batch.is_empty.return_value = True
        scheduler.running_batch.batch_is_full = False
        scheduler.tree_cache = MagicMock()
        scheduler.tree_cache.protected_size.return_value = 0
        scheduler.req_to_token_pool = MagicMock()
        scheduler.hisparse_coordinator = MagicMock()
        scheduler.result_queue = deque()
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        # Support _kv_snap diagnostic logging in patched schedulers
        scheduler.token_to_kv_pool_allocator = MagicMock()
        scheduler.token_to_kv_pool_allocator.available_size.return_value = 1000
        scheduler.max_total_num_tokens = 1000
        scheduler._get_token_info = MagicMock(
            return_value=PoolStats(
                full_num_used=0,
                full_token_usage=0,
                full_available_size=1000,
                full_evictable_size=0,
            )
        )
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.hisparse_coordinator = None
        scheduler.decode_offload_manager = None
        scheduler.server_args = MagicMock()
        scheduler.waiting_queue = []
        # pause_generation zeros gen_throughput and flushes KV events.
        scheduler.metrics_reporter = MagicMock()
        scheduler.metrics_reporter.current_scheduler_metrics_enabled = False
        scheduler.kv_events_publisher = MagicMock()
        return scheduler

    def _make_req(self, rid: str, finished: bool = False) -> Req:
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", [1, 2, 3]),
            sampling_params=SamplingParams(),
        )
        if finished:
            req.finished_reason = MagicMock()
        return req

    def _make_batch(
        self,
        scheduler: Scheduler,
        reqs: List[Req],
        forward_mode: Optional[ForwardMode] = None,
        with_tensors: bool = False,
    ) -> ScheduleBatch:
        batch = ScheduleBatch(reqs=reqs)
        batch.device = "cpu"
        batch.forward_mode = forward_mode
        batch.req_to_token_pool = scheduler.req_to_token_pool
        batch.token_to_kv_pool_allocator = scheduler.token_to_kv_pool_allocator
        batch.tree_cache = scheduler.tree_cache
        batch.hisparse_coordinator = None
        batch.model_config = MagicMock(is_encoder_decoder=False)
        batch.sampling_info = MagicMock()
        batch.spec_info = None
        batch.multimodal_inputs = None
        if with_tensors:
            batch_size = len(reqs)
            batch.req_pool_indices = torch.arange(batch_size, dtype=torch.int64)
            batch.req_pool_indices_cpu = torch.arange(batch_size, dtype=torch.int64)
            batch.seq_lens = torch.full((batch_size,), 4, dtype=torch.int64)
            batch.orig_seq_lens = torch.full((batch_size,), 4, dtype=torch.int32)
            batch.seq_lens_cpu = torch.full((batch_size,), 4, dtype=torch.int64)
            batch.input_ids = None
        return batch

    def _spy_requeue(self, scheduler: Scheduler) -> List[dict]:
        requeue_log: List[dict] = []

        def record(req):
            requeue_log.append({"req": req, "is_retracted": req.is_retracted})

        scheduler._add_request_to_queue = MagicMock(side_effect=record)
        return requeue_log

    def _decode_req_with_pending_offload(
        self, scheduler: Scheduler, tp_world_size: int = 1, offload: bool = True
    ) -> Tuple[Req, List[Tuple[str, bool]]]:
        req = Req(
            rid="run",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2, 3]),
            sampling_params=SamplingParams(),
        )
        req.output_ids.extend([4, 5, 6])
        req.kv.req_pool_idx = 0
        # Committed == allocated: without spec decoding, release_kv_cache
        # asserts there is no overallocated tail.
        req.kv.kv_committed_len = 5
        req.kv.kv_allocated_len = 5

        copy = _PendingCopy()
        controller = MagicMock(ack_write_queue=[])
        controller.ack_backup_queue.qsize.return_value = 0

        def write(device_indices, node_id, extra_pools=()):
            controller.ack_write_queue.append(HiCacheAck(None, copy, [node_id]))
            return torch.arange(len(device_indices))

        controller.write.side_effect = write

        manager = object.__new__(DecodeKVCacheOffloadManager)
        # Not a UnifiedSWAKVPool, so offloads carry no extra SWA pool transfers.
        manager.kv_cache = None
        manager.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(8).unsqueeze(0)
        )
        manager.page_size = 1
        manager.offload_stride = 1
        manager.request_counter = 0
        manager.tp_world_size = tp_world_size
        manager.tp_group = None
        manager.cache_controller = controller
        manager.decode_host_mem_pool = MagicMock()
        manager.ongoing_offload = {}
        manager.ongoing_backup = {}
        manager.offloaded_state = WeakKeyDictionary()
        manager.offload_inflight = WeakKeyDictionary()
        if offload:
            self.assertTrue(manager.offload_kv_cache(req))
        scheduler.decode_offload_manager = manager

        frees: List[Tuple[str, bool]] = []

        def record_free(kv_info, ranges):
            frees.append((req.rid, copy.done))

        # release_kv_cache: an unclaimed row is freed through free_kv_row, then
        # the req_to_token row is given back (a real pool clears req_pool_idx).
        scheduler.tree_cache.claim_kv_row.return_value = False
        scheduler.tree_cache.free_kv_row.side_effect = record_free
        scheduler.token_to_kv_pool_allocator.page_size = 1
        scheduler.tree_cache.token_to_kv_pool_allocator = (
            scheduler.token_to_kv_pool_allocator
        )
        scheduler.tree_cache.req_to_token_pool.free.side_effect = lambda released_req: (
            setattr(released_req.kv, "req_pool_idx", None)
        )
        return req, frees

    def _retract_by_pause(self, scheduler: Scheduler, req: Req):
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        scheduler.disagg_decode_prealloc_queue = MagicMock()
        scheduler.running_batch = self._make_batch(
            scheduler, reqs=[req], with_tensors=True
        )
        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

    def _retract_by_kv_full(self, scheduler: Scheduler, req: Req):
        batch = self._make_batch(
            scheduler, reqs=[req], forward_mode=ForwardMode.DECODE, with_tensors=True
        )
        batch.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.token_to_kv_pool_allocator.page_size = 1
        scheduler.token_to_kv_pool_allocator.check_decode_capacity.return_value = False
        scheduler.tree_cache.req_to_token_pool.mamba_allocator = None
        scheduler.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        scheduler.ipc_channels = MagicMock()
        scheduler.beam_coordinator = MagicMock()
        scheduler.update_running_batch(batch)

    def test_decode_pause_aborts_image_request_without_replaying_text_ids(self):
        scheduler = self._new_scheduler()
        req, _ = self._decode_req_with_pending_offload(scheduler, offload=False)
        req.multimodal_inputs = object()
        output_ids = list(req.output_ids)
        emitted = []
        scheduler.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, _: emitted.extend(reqs)
        )

        self._retract_by_pause(scheduler, req)

        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.status_code, 503)
        self.assertIsNone(req.kv.req_pool_idx)
        self.assertEqual(list(req.output_ids), output_ids)
        self.assertEqual(emitted, [req])
        scheduler.disagg_decode_prealloc_queue.hold_rebootstrap.assert_not_called()

    def test_inplace_only_sets_flag(self):
        """in_place pause should only set _engine_paused and return."""
        scheduler = self._new_scheduler()
        scheduler.last_batch = MagicMock()
        scheduler.cur_batch_for_debug = MagicMock()
        scheduler.chunked_req = MagicMock()

        original_last_batch = scheduler.last_batch
        original_cur_batch = scheduler.cur_batch_for_debug
        original_chunked_req = scheduler.chunked_req

        scheduler.pause_generation(PauseGenerationReqInput(mode="in_place"))

        self.assertTrue(scheduler._engine_paused)
        # All state must be preserved — no mutation
        self.assertIs(scheduler.last_batch, original_last_batch)
        self.assertIs(scheduler.cur_batch_for_debug, original_cur_batch)
        self.assertIs(scheduler.chunked_req, original_chunked_req)

    def test_paused_engine_accounting_uses_current_scheduler_state(self):
        scheduler = self._new_scheduler()
        scheduler.is_fully_idle = MagicMock()

        for is_idle in (True, False):
            with self.subTest(is_idle=is_idle):
                scheduler.is_fully_idle.return_value = is_idle
                scheduler.metrics_reporter.reset_mock()

                scheduler._record_scheduler_state_for_paused_engine()

                if is_idle:
                    scheduler.metrics_reporter.record_scheduler_idle.assert_called_once_with()
                    scheduler.metrics_reporter.record_scheduler_active.assert_not_called()
                else:
                    scheduler.metrics_reporter.record_scheduler_active.assert_called_once()
                    scheduler.metrics_reporter.record_scheduler_idle.assert_not_called()

    def test_inplace_does_not_drain_overlap_queue(self):
        """in_place should not process the overlap result_queue."""
        scheduler = self._new_scheduler()
        scheduler.enable_overlap = True
        scheduler.last_batch = MagicMock()
        scheduler.result_queue = deque([(MagicMock(), MagicMock())])

        scheduler.pause_generation(PauseGenerationReqInput(mode="in_place"))

        self.assertTrue(scheduler._engine_paused)
        self.assertEqual(len(scheduler.result_queue), 1)

    def test_inplace_does_not_merge_batch(self):
        """in_place should not filter or merge last_batch into running_batch."""
        scheduler = self._new_scheduler()
        last_batch = MagicMock()
        last_batch.forward_mode.is_extend.return_value = True
        scheduler.last_batch = last_batch

        scheduler.pause_generation(PauseGenerationReqInput(mode="in_place"))

        last_batch.filter_batch.assert_not_called()
        scheduler.running_batch.merge_batch.assert_not_called()

    def test_abort_mode_rejected_at_scheduler(self):
        """abort mode must be rejected by the scheduler-side assert."""
        scheduler = self._new_scheduler()

        with self.assertRaises(AssertionError):
            scheduler.pause_generation(PauseGenerationReqInput(mode="abort"))

    def test_default_mode_rejected_at_scheduler(self):
        """bare PauseGenerationReqInput defaults to abort and must be rejected."""
        scheduler = self._new_scheduler()

        with self.assertRaises(AssertionError):
            scheduler.pause_generation(PauseGenerationReqInput())

    def test_retract_clears_last_batch_state(self):
        """retract mode should clear last_batch and cur_batch_for_debug."""
        scheduler = self._new_scheduler()
        scheduler.last_batch = MagicMock()
        scheduler.last_batch.forward_mode.is_extend.return_value = False
        scheduler.cur_batch_for_debug = MagicMock()

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertTrue(scheduler._engine_paused)
        self.assertIsNone(scheduler.last_batch)
        self.assertIsNone(scheduler.cur_batch_for_debug)

    def test_retract_requeues_running_then_last_fold_in(self):
        """retract requeues running reqs first, then last extend reqs, all released."""
        scheduler = self._new_scheduler()
        run_req_a = self._make_req("run-a")
        run_req_b = self._make_req("run-b")
        last_req = self._make_req("last")
        scheduler.running_batch = self._make_batch(
            scheduler, reqs=[run_req_a, run_req_b], with_tensors=True
        )
        scheduler.running_batch.batch_is_full = True
        scheduler.last_batch = self._make_batch(
            scheduler,
            reqs=[last_req],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        scheduler.chunked_req = MagicMock()
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(
            [entry["req"] for entry in requeue_log], [run_req_a, run_req_b, last_req]
        )
        self.assertTrue(all(entry["is_retracted"] for entry in requeue_log))
        self.assertEqual(
            [req.retraction_count for req in (run_req_a, run_req_b, last_req)],
            [1, 1, 1],
        )
        self.assertEqual(scheduler.running_batch.reqs, [])
        self.assertFalse(scheduler.running_batch.batch_is_full)
        self.assertIsNone(scheduler.chunked_req)
        self.assertIsNone(scheduler.last_batch)

    def test_retract_after_dp_conversion_releases_each_req_once(self):
        """retract after DP attention converted the running batch to extend
        (running_batch is last_batch) releases each request once."""
        scheduler = self._new_scheduler()
        run_req_a = self._make_req("run-a")
        run_req_b = self._make_req("run-b")
        converted = self._make_batch(
            scheduler,
            reqs=[run_req_a, run_req_b],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        scheduler.running_batch = converted
        scheduler.last_batch = converted
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(
            [entry["req"] for entry in requeue_log], [run_req_a, run_req_b]
        )
        self.assertEqual(
            [req.retraction_count for req in (run_req_a, run_req_b)], [1, 1]
        )

    def test_retract_with_empty_running_uses_last_batch_reqs(self):
        """retract with empty running batch releases and requeues the last extend reqs."""
        scheduler = self._new_scheduler()
        last_req = self._make_req("last")
        scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=True)
        scheduler.last_batch = self._make_batch(
            scheduler,
            reqs=[last_req],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        scheduler.chunked_req = MagicMock()
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual([entry["req"] for entry in requeue_log], [last_req])
        self.assertTrue(requeue_log[0]["is_retracted"])
        self.assertEqual(last_req.retraction_count, 1)
        self.assertEqual(scheduler.running_batch.reqs, [])
        self.assertFalse(scheduler.running_batch.batch_is_full)
        self.assertIsNone(scheduler.chunked_req)

    def test_retract_fold_in_releases_via_scheduler_hisparse_coordinator(self):
        """retract of a folded-in last extend batch must release through the scheduler-owned hisparse coordinator."""
        scheduler = self._new_scheduler()
        scheduler.hisparse_coordinator = MagicMock()
        last_req = self._make_req("last")
        scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=True)
        scheduler.last_batch = self._make_batch(
            scheduler,
            reqs=[last_req],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        scheduler.hisparse_coordinator.retract_req.assert_called_once_with(last_req)
        self.assertEqual([entry["req"] for entry in requeue_log], [last_req])

    def test_retract_disagg_prefill_excludes_last_batch(self):
        """retract under disagg prefill must not release or requeue last extend reqs."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        run_req = self._make_req("run")
        last_req = self._make_req("last")
        scheduler.running_batch = self._make_batch(
            scheduler, reqs=[run_req], with_tensors=True
        )
        scheduler.last_batch = self._make_batch(
            scheduler,
            reqs=[last_req],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual([entry["req"] for entry in requeue_log], [run_req])
        self.assertEqual(run_req.retraction_count, 1)
        self.assertEqual(last_req.retraction_count, 0)
        self.assertFalse(last_req.is_retracted)

    def test_retract_decode_last_batch_only_retracts_running(self):
        """retract with a decode last batch only releases and requeues running reqs."""
        scheduler = self._new_scheduler()
        run_req = self._make_req("run")
        running = self._make_batch(
            scheduler,
            reqs=[run_req],
            forward_mode=ForwardMode.DECODE,
            with_tensors=True,
        )
        scheduler.running_batch = running
        scheduler.last_batch = running
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual([entry["req"] for entry in requeue_log], [run_req])
        self.assertEqual(run_req.retraction_count, 1)
        self.assertEqual(scheduler.running_batch.reqs, [])

    def test_retract_partial_finished_running_batch(self):
        """retract with mixed finished/unfinished reqs only releases the unfinished ones."""
        scheduler = self._new_scheduler()
        req_unfinished_a = self._make_req("unfinished-a")
        req_finished = self._make_req("finished", finished=True)
        req_unfinished_b = self._make_req("unfinished-b")
        scheduler.running_batch = self._make_batch(
            scheduler,
            reqs=[req_unfinished_a, req_finished, req_unfinished_b],
            with_tensors=True,
        )
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(
            [entry["req"] for entry in requeue_log],
            [req_unfinished_a, req_unfinished_b],
        )
        self.assertEqual(req_unfinished_a.retraction_count, 1)
        self.assertEqual(req_unfinished_b.retraction_count, 1)
        self.assertEqual(req_finished.retraction_count, 0)
        self.assertFalse(req_finished.is_retracted)
        self.assertEqual(scheduler.running_batch.reqs, [])

    def test_retract_empty_post_fold_clears_chunked_req_and_batch_is_full(self):
        """retract with nothing to retract still clears chunked_req and batch_is_full."""
        scheduler = self._new_scheduler()
        scheduler.running_batch = ScheduleBatch(reqs=[], batch_is_full=True)
        scheduler.chunked_req = MagicMock()
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(requeue_log, [])
        self.assertIsNone(scheduler.chunked_req)
        self.assertFalse(scheduler.running_batch.batch_is_full)

    def test_retract_all_finished_clears_fields_without_requeue(self):
        """retract with only finished reqs clears fields but releases nothing."""
        scheduler = self._new_scheduler()
        req_finished_a = self._make_req("finished-a", finished=True)
        req_finished_b = self._make_req("finished-b", finished=True)
        scheduler.running_batch = self._make_batch(
            scheduler, reqs=[req_finished_a, req_finished_b]
        )
        scheduler.running_batch.batch_is_full = True
        scheduler.chunked_req = MagicMock()
        requeue_log = self._spy_requeue(scheduler)

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(requeue_log, [])
        self.assertEqual(req_finished_a.retraction_count, 0)
        self.assertEqual(req_finished_b.retraction_count, 0)
        self.assertEqual(scheduler.running_batch.reqs, [])
        self.assertFalse(scheduler.running_batch.batch_is_full)
        self.assertIsNone(scheduler.chunked_req)

    def test_retract_drain_happens_once_before_release(self):
        """retract with overlap drains the result_queue once before releasing reqs."""
        scheduler = self._new_scheduler()
        scheduler.enable_overlap = True
        last_req = self._make_req("last")
        scheduler.running_batch = ScheduleBatch(reqs=[])
        scheduler.last_batch = self._make_batch(
            scheduler,
            reqs=[last_req],
            forward_mode=ForwardMode.EXTEND,
            with_tensors=True,
        )
        scheduler.result_queue = deque([(MagicMock(), MagicMock())])
        event_log: List[str] = []

        def process_result(batch, result):
            self.assertFalse(scheduler.result_queue)
            event_log.append("drain")

        scheduler.process_batch_result = MagicMock(side_effect=process_result)
        scheduler._add_request_to_queue = MagicMock(
            side_effect=lambda req: event_log.append(
                "requeue-released" if req.is_retracted else "requeue-unreleased"
            )
        )

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(event_log, ["drain", "requeue-released"])
        self.assertEqual(len(scheduler.result_queue), 0)

    def test_retract_empty_running_batch_requeues_nothing(self):
        """retract with empty running_batch must not release or requeue any request."""
        scheduler = self._new_scheduler()

        scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertTrue(scheduler._engine_paused)
        self.assertEqual(len(scheduler.waiting_queue), 0)
        self.assertEqual(scheduler.running_batch.reqs, [])

    def test_retract_disagg_prefill_keeps_live_chunked_req(self):
        """disagg-PREFILL retract must leave a live mid-chunk chunked_req untouched."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler._add_request_to_queue = MagicMock()
        scheduler.last_batch = None

        chunked_req = MagicMock()
        chunked_req.finished.return_value = False
        scheduler.chunked_req = chunked_req

        with patch("sglang.srt.managers.scheduler.retract_all") as mock_retract_all:
            scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        mock_retract_all.assert_not_called()
        scheduler._add_request_to_queue.assert_not_called()
        self.assertIs(scheduler.chunked_req, chunked_req)

    def test_retract_drains_overlap_queue(self):
        """Single-result retract must preserve the existing chunk-preparation state."""
        for mode in (
            DisaggregationMode.NULL,
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
        ):
            with self.subTest(mode=mode):
                scheduler = self._new_scheduler()
                scheduler.enable_overlap = True
                scheduler.disaggregation_mode = mode
                batch = ScheduleBatch(reqs=[], forward_mode=ForwardMode.EXTEND)
                result = SimpleNamespace(delay_sample_func=None)
                scheduler.last_batch = batch
                scheduler.result_queue = deque([(batch, result)])
                scheduler.process_batch_result = MagicMock()

                scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

                scheduler.process_batch_result.assert_called_once_with(batch, result)
                self.assertFalse(scheduler.result_queue)
                self.assertFalse(batch.prefill_chunk_processed)

    def test_pd_decode_retract_requeues_for_rebootstrap(self):
        """PD decode retract should rebootstrap instead of resuming stale CPU KV."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        scheduler.last_batch = None
        scheduler._add_request_to_queue = MagicMock()
        scheduler.disagg_decode_prealloc_queue = MagicMock()

        req = SimpleNamespace(
            finished=lambda: False,
            output_ids=[10, 11, 12],
            time_stats=MagicMock(),
            multimodal_inputs=None,
        )
        scheduler.running_batch.reqs = [req]

        with patch("sglang.srt.managers.scheduler.retract_all") as mock_retract_all:
            scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        scheduler._add_request_to_queue.assert_not_called()
        scheduler.disagg_decode_prealloc_queue.hold_rebootstrap.assert_called_once_with(
            req
        )
        self.assertEqual(req.output_ids, [10, 11])
        self.assertEqual(req.pd_rebootstrap_forced_output_id, 12)
        self.assertTrue(req.pd_rebootstrap_in_progress)
        # Rebootstrap recomputes the KV from the prefill, so the retract must skip
        # the device->host KV offload rather than offload-then-delete it.
        mock_retract_all.assert_called_once()
        self.assertEqual(mock_retract_all.call_args.kwargs["offload_kv"], False)

    def test_pd_decode_retract_includes_transferred_waiting_reqs(self):
        """A transferred request waiting for a running slot holds a request row
        and KV; retract must rebuild it too, so a paused flush cannot free it."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        scheduler.disagg_decode_prealloc_queue = MagicMock()

        def _req(rid, req_pool_idx):
            return SimpleNamespace(
                rid=rid,
                finished=lambda: False,
                output_ids=[7],
                time_stats=MagicMock(),
                multimodal_inputs=None,
                kv=SimpleNamespace(holds_kv=req_pool_idx is not None),
            )

        running = _req("running", 0)
        staged = _req("staged", 1)
        unstaged = _req("unstaged", None)
        scheduler.running_batch.reqs = [running]
        scheduler.waiting_queue = [staged, unstaged]

        with patch("sglang.srt.managers.scheduler.retract_all") as mock_retract_all:
            scheduler.pause_generation(PauseGenerationReqInput(mode="retract"))

        self.assertEqual(mock_retract_all.call_args.kwargs["reqs"], [running, staged])
        self.assertEqual(scheduler.waiting_queue, [unstaged])
        held = [
            c.args[0]
            for c in scheduler.disagg_decode_prealloc_queue.hold_rebootstrap.call_args_list
        ]
        self.assertEqual(held, [running, staged])

    def test_pd_decode_retract_completes_offload_before_free(self):
        """PD decode retract must not free KV an offload copy is still reading, and
        must not leave offload acks that keep the paused engine from going idle."""
        scheduler = self._new_scheduler()
        req, frees = self._decode_req_with_pending_offload(scheduler)

        self._retract_by_pause(scheduler, req)

        self.assertEqual(frees, [("run", True)])
        self.assertEqual(scheduler.decode_offload_manager.ongoing_offload, {})

    def test_kv_full_retract_completes_offload_before_free(self):
        """A KV-full retract that aborts the last decode request must not free KV an
        offload copy is still reading."""
        scheduler = self._new_scheduler()
        req, frees = self._decode_req_with_pending_offload(scheduler)

        self._retract_by_kv_full(scheduler, req)

        self.assertEqual(frees, [("run", True)])

    def test_retraction_refused_while_any_rank_tracks_an_offload_copy(self):
        """Retraction must be refused on every rank, before any KV is freed, while any
        rank still tracks a device-to-host offload copy after the drain."""
        min_op, max_op = torch.distributed.ReduceOp.MIN, torch.distributed.ReduceOp.MAX
        for case, entrypoint, tp_size, offload, peer_acks, peer_pending in (
            # Nothing is tracked here at the call site; only the peer has a copy.
            ("peer_only", self._retract_by_kv_full, 2, False, [0, 0], 1),
            # This rank has an ack the peer lacks, so the MIN drain leaves its copy.
            ("asymmetric_acks", self._retract_by_pause, 2, True, [0, 0], 0),
            # A tracked copy whose ack is missing; checked locally at TP1.
            ("tracked_without_ack", self._retract_by_pause, 1, True, None, None),
        ):
            with self.subTest(case=case):
                scheduler = self._new_scheduler()
                req, frees = self._decode_req_with_pending_offload(
                    scheduler, tp_world_size=tp_size, offload=offload
                )
                manager = scheduler.decode_offload_manager
                if case == "tracked_without_ack":
                    manager.cache_controller.ack_write_queue.clear()
                    manager.ongoing_offload.clear()
                ops = []
                all_reduce = _all_reduce_with_peer(ops, peer_acks, peer_pending)
                with patch.object(
                    torch.distributed, "all_reduce", side_effect=all_reduce
                ):
                    if case == "asymmetric_acks":
                        # The per-iteration drain only waits for the peer: it neither
                        # fails closed nor adds a collective.
                        manager.check_offload_progress()
                        self.assertEqual(ops, [min_op])
                        ops.clear()
                    with self.assertRaisesRegex(RuntimeError, "refusing to retract"):
                        entrypoint(scheduler, req)

                self.assertEqual(frees, [])
                if tp_size > 1:
                    # A rank that skips the MAX leaves the other ranks waiting in it.
                    self.assertIn(max_op, ops)

    def test_pending_storage_backup_ack_does_not_block_retraction(self):
        """A storage-backup ack left queued by the MIN drain must not block retraction:
        backups read only host memory."""
        scheduler = self._new_scheduler()
        req, frees = self._decode_req_with_pending_offload(scheduler, tp_world_size=2)
        # Only this rank has the ack, so the MIN over backup counts leaves it queued.
        controller = scheduler.decode_offload_manager.cache_controller
        controller.ack_backup_queue.qsize.return_value = 1
        all_reduce = _all_reduce_with_peer([], [1, 0], 0)
        with patch.object(torch.distributed, "all_reduce", side_effect=all_reduce):
            self._retract_by_pause(scheduler, req)

        self.assertEqual(frees, [("run", True)])

    def test_pd_decode_continue_releases_held_rebootstrap(self):
        """continue_generation must enqueue staged rebootstrap reqs on resume."""
        scheduler = self._new_scheduler()
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        scheduler.disagg_decode_prealloc_queue = MagicMock()
        scheduler._engine_paused = True

        scheduler.continue_generation(
            ContinueGenerationReqInput(torch_empty_cache=False)
        )

        scheduler.disagg_decode_prealloc_queue.enqueue_held_rebootstrap.assert_called_once_with()
        self.assertFalse(scheduler._engine_paused)

    def test_overlap_decode_retract_finishes_submitted_batch_before_resume(self):
        self._assert_overlap_decode_retract_resume(same_round_resume=False)

    def test_overlap_decode_retract_and_resume_in_same_input_round(self):
        self._assert_overlap_decode_retract_resume(same_round_resume=True)

    def test_overlap_decode_abort_before_retract_finishes_without_resume(self):
        self._assert_overlap_decode_retract_resume(
            same_round_resume=False, abort_before_pause=True
        )

    def test_overlap_decode_repeated_retract_drains_once_before_resume(self):
        self._assert_overlap_decode_retract_resume(
            same_round_resume=True, repeat_retract=True
        )

    def _assert_overlap_decode_retract_resume(
        self,
        *,
        same_round_resume: bool,
        abort_before_pause: bool = False,
        repeat_retract: bool = False,
    ):
        """Dispatch controls in order and consume overlap results before retract."""
        scheduler = self._new_scheduler()
        scheduler.gracefully_exit = False
        scheduler._deferred_input_requests = []
        scheduler.enable_overlap = True
        scheduler.enable_continuous_input_polling = False
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
        scheduler._poll_timeout_aborts = MagicMock(return_value=[])
        scheduler._sched_idled = False
        scheduler.dllm_manager = SimpleNamespace(any_staging_reqs=lambda: False)
        scheduler.is_fully_idle = lambda for_health_check=False: True
        scheduler.is_disable_overlap_for_batch = MagicMock(return_value=False)
        scheduler._apply_war_barrier = MagicMock()
        scheduler.on_idle = MagicMock()
        scheduler.ngram_embedding_manager = SimpleNamespace(
            prepare_for_forward=lambda batch, chunked_req: batch
        )
        scheduler.process_decode_queue = MagicMock(return_value=True)
        scheduler.scheduler_stage_metrics = None
        scheduler.session_controller = MagicMock()
        scheduler.flush_wrapper = MagicMock()
        scheduler.external_corpus_manager = None
        scheduler.rust_server = None
        scheduler.mm_receiver = None
        scheduler.dllm_config = None
        scheduler.grammar_manager = MagicMock()
        scheduler.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
        takes = []

        def take_preallocated():
            self.assertFalse(scheduler._engine_paused)
            takes.append(scheduler._engine_paused)

        scheduler._take_preallocated_requests = take_preallocated
        req = self._make_req("decode")
        req.sampling_params.normalize(None)
        req.origin_input_ids.append(4)
        req.kv.req_pool_idx = 3
        req.kv.kv_allocated_len = 4
        req.kv.kv_committed_len = 4
        req.output_ids.append(11)
        events = []
        test = self

        class Allocator:
            page_size = 1
            device = torch.device("cpu")
            free_segments = BaseTokenToKVPoolAllocator.free_segments
            free_segment = BaseTokenToKVPoolAllocator.free_segment
            _page_disjoint = BaseTokenToKVPoolAllocator._page_disjoint

            def __init__(self):
                self.freed = []

            def free_group_begin(self):
                pass

            def free_group_end(self):
                pass

            def free(self, indices):
                test.assertEqual(indices.tolist(), list(range(101, 107)))
                test.assertEqual(self.freed, [])
                test.assertEqual(len(scheduler.result_queue), 0)
                test.assertTrue(req.kv.holds_kv)
                test.assertFalse(req.is_retracted)
                test.assertEqual(req.kv.kv_committed_len, 6)
                test.assertEqual(req.kv.kv_allocated_len, 6)
                test.assertEqual(
                    list(req.output_ids),
                    [11, 12] if abort_before_pause else [11, 12, 13],
                )
                test.assertEqual(req.finished(), abort_before_pause)
                self.freed.extend(indices.tolist())
                events.append(("free_kv", tuple(self.freed)))

        allocator = Allocator()

        class Pool:
            free = ReqToTokenPool.free

            def __init__(self):
                self.req_to_token = torch.full((4, 8), -1, dtype=torch.int64)
                self.req_to_token[3, :4] = torch.arange(101, 105)
                self.freed_rows = []

            def free_rows(self, rows):
                test.assertEqual(rows, [3])
                test.assertEqual(self.freed_rows, [])
                test.assertEqual(allocator.freed, list(range(101, 107)))
                test.assertEqual(len(scheduler.result_queue), 0)
                test.assertTrue(req.kv.holds_kv)
                self.freed_rows.extend(rows)
                events.append(("free_row", tuple(rows)))

        pool = Pool()
        scheduler.req_to_token_pool = pool
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.tree_cache = RadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
            )
        )

        class Prealloc:
            def __init__(self):
                self.held = []
                self.enqueued = []
                self.queue = []
                self.retracted_queue = []

            def prefetch_prefill_dp_rank_queries(self):
                test.assertFalse(scheduler._engine_paused)

            def hold_rebootstrap(self, held_req):
                test.assertIs(held_req, req)
                test.assertTrue(scheduler._engine_paused)
                test.assertFalse(req.kv.holds_kv)
                test.assertTrue(req.kv.is_kv_released)
                test.assertEqual(len(scheduler.result_queue), 0)
                test.assertEqual(list(req.output_ids), [11, 12])
                test.assertEqual(req.pd_rebootstrap_forced_output_id, 13)
                self.held.append(held_req)

            def enqueue_held_rebootstrap(self):
                test.assertEqual(self.held, [req])
                self.enqueued.extend(self.held)
                self.held = []

        prealloc = Prealloc()
        scheduler.disagg_decode_prealloc_queue = prealloc
        batches = [
            ScheduleBatch(
                reqs=[req],
                forward_mode=ForwardMode.DECODE,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            for _ in range(3)
        ]
        running, first, second = batches
        plans = [
            SimpleNamespace(running_batch=running, batch_to_run=first),
            SimpleNamespace(running_batch=running, batch_to_run=second),
            SimpleNamespace(running_batch=running, batch_to_run=None),
        ]

        def get_next(running_batch):
            self.assertFalse(scheduler._engine_paused)
            if not plans:
                raise StopIteration
            return plans.pop(0)

        scheduler.get_next_disagg_decode_batch_to_run = get_next
        pause = PauseGenerationReqInput(mode="retract")
        resume = ContinueGenerationReqInput(torch_empty_cache=False)
        if abort_before_pause:
            recv_rounds = [[], [AbortReq(rid=req.rid), pause], []]
        elif repeat_retract:
            recv_rounds = [
                [],
                [pause, PauseGenerationReqInput(mode="retract"), resume],
                [],
            ]
        elif same_round_resume:
            recv_rounds = [[], [pause, resume], []]
        else:
            recv_rounds = [[], [pause], [], [resume], []]
        received_after_launch = []

        def recv_requests(local_reqs=None):
            if not recv_rounds:
                raise StopIteration
            recv_reqs = recv_rounds.pop(0)
            if not scheduler._engine_paused:
                received_after_launch.append(len(results))
            return recv_reqs

        scheduler.request_receiver = SimpleNamespace(recv_requests=recv_requests)
        pause_snapshot = {}
        results = []

        def run_batch(batch):
            self.assertTrue(req.kv.holds_kv)
            self.assertFalse(req.is_retracted)
            self.assertFalse(scheduler._engine_paused)
            token = 12 + len(results)
            self.assertLess(token, 14)
            pos = req.kv.kv_allocated_len
            pool.req_to_token[3, pos] = 101 + pos
            req.kv.kv_allocated_len += 1
            req.kv.kv_committed_len += 1
            result = GenerationBatchResult(next_token_ids=[token])
            result.token = token
            result.sampled = False
            result.processed = False
            results.append(result)
            events.append(("launch", token, req.kv.holds_kv))
            return result

        scheduler.metrics_reporter.num_generated_tokens = 0
        scheduler.metrics_reporter.forward_ct_decode = 0
        terminal_outputs = []

        def stream_output(reqs, return_logprob):
            if req.finished() and not terminal_outputs:
                terminal_outputs.append(req.finished_reason)
                events.append(("terminal", tuple(req.output_ids)))

        processor = SchedulerBatchResultProcessor(
            is_generation=True,
            disaggregation_mode=DisaggregationMode.DECODE,
            enable_overlap=True,
            enable_overlap_mlx=False,
            model_config=SimpleNamespace(think_end_ids=None),
            token_to_kv_pool_allocator=allocator,
            tree_cache=scheduler.tree_cache,
            hisparse_coordinator=None,
            req_to_token_pool=pool,
            decode_offload_manager=None,
            metrics_collector=None,
            metrics_reporter=scheduler.metrics_reporter,
            draft_worker=None,
            model_worker=SimpleNamespace(),
            logprob_result_processor=None,
            output_streamer=SimpleNamespace(stream_output=stream_output),
            beam_coordinator=MagicMock(),
            abort_request=scheduler.abort_request,
        )

        def sample(result, batch):
            if batch is None or result is None:
                return
            self.assertEqual(
                req.kv.holds_kv, not (abort_before_pause and result.token == 13)
            )
            self.assertFalse(req.is_retracted)
            self.assertFalse(result.sampled)
            expected = [11] if result.token == 12 else [11, 12]
            self.assertEqual(list(req.output_ids), expected)
            self.assertIs(batch.reqs[0], req)
            result.sampled = True
            events.append(("sample", result.token, tuple(req.output_ids)))

        def process(batch, result):
            self.assertTrue(result.sampled)
            self.assertFalse(result.processed)
            self.assertIs(batch.reqs[0], req)
            result.processed = True
            processor.process_batch_result_decode(batch, result)
            events.append(("process", result.token, tuple(req.output_ids)))

        def dispatch(recv_req):
            if isinstance(recv_req, AbortReq):
                scheduler.abort_request(recv_req)
                self.assertIsInstance(req.to_finish, FINISH_ABORT)
                self.assertFalse(req.finished())
                self.assertTrue(req.kv.holds_kv)
                events.append(("abort", len(scheduler.result_queue)))
            elif isinstance(recv_req, PauseGenerationReqInput):
                scheduler.pause_generation(recv_req)
                pause_snapshot.update(
                    queue=len(scheduler.result_queue),
                    holds_kv=req.kv.holds_kv,
                    retracted=req.is_retracted,
                    output_ids=list(req.output_ids),
                    forced_token=req.pd_rebootstrap_forced_output_id,
                    allocated=req.kv.kv_allocated_len,
                    committed=req.kv.kv_committed_len,
                    last_batch=scheduler.last_batch,
                    held=list(prealloc.held),
                )
            elif isinstance(recv_req, ContinueGenerationReqInput):
                scheduler.continue_generation(recv_req)
                events.append(("resume", len(scheduler.result_queue)))
            else:
                self.fail(f"Unexpected request: {type(recv_req)}")

        scheduler.run_batch = run_batch
        scheduler.launch_batch_sample_if_needed = sample
        scheduler.process_batch_result = process
        scheduler._request_dispatcher = dispatch
        with (
            get_parallel().override(
                pp_size=1, pp_rank=0, attn_tp_rank=0, attn_cp_rank=0
            ),
            self.assertRaises(StopIteration),
        ):
            scheduler.event_loop_overlap_disagg_decode()

        expected_events = [
            ("launch", 12, True),
            ("sample", 12, (11,)),
            ("launch", 13, True),
        ]
        if abort_before_pause:
            expected_events.extend(
                [
                    ("abort", 2),
                    ("free_kv", tuple(range(101, 107))),
                    ("free_row", (3,)),
                    ("terminal", (11, 12)),
                    ("process", 12, (11, 12)),
                    ("sample", 13, (11, 12)),
                    ("process", 13, (11, 12)),
                ]
            )
            self.assertIsInstance(req.finished_reason, FINISH_ABORT)
            self.assertIsNone(req.to_finish)
            self.assertEqual(terminal_outputs, [req.finished_reason])
        else:
            expected_events.extend(
                [
                    ("process", 12, (11, 12)),
                    ("sample", 13, (11, 12)),
                    ("process", 13, (11, 12, 13)),
                    ("free_kv", tuple(range(101, 107))),
                    ("free_row", (3,)),
                    ("resume", 0),
                ]
            )
            self.assertEqual(terminal_outputs, [])
        self.assertEqual(events, expected_events)
        self.assertEqual(pause_snapshot["queue"], 0)
        self.assertFalse(pause_snapshot["holds_kv"])
        self.assertEqual(pause_snapshot["retracted"], not abort_before_pause)
        self.assertEqual(pause_snapshot["output_ids"], [11, 12])
        self.assertEqual(
            pause_snapshot["forced_token"], None if abort_before_pause else 13
        )
        self.assertEqual(pause_snapshot["allocated"], 0)
        self.assertEqual(pause_snapshot["committed"], 6 if abort_before_pause else 0)
        self.assertIsNone(pause_snapshot["last_batch"])
        self.assertEqual(pause_snapshot["held"], [] if abort_before_pause else [req])
        self.assertTrue(all(r.sampled and r.processed for r in results))
        self.assertEqual(allocator.freed, list(range(101, 107)))
        self.assertEqual(pool.freed_rows, [3])
        self.assertEqual(prealloc.enqueued, [] if abort_before_pause else [req])
        self.assertEqual(prealloc.held, [])
        self.assertEqual(takes, [False] if abort_before_pause else [False, False])
        self.assertEqual(
            received_after_launch, [1, 2] if abort_before_pause else [1, 2, 2]
        )
        self.assertEqual(
            scheduler.process_decode_queue.call_count, 2 if abort_before_pause else 4
        )
        self.assertEqual(len(scheduler.result_queue), 0)
        self.assertIsNone(scheduler.last_batch)
        self.assertIsNone(scheduler.cur_batch_for_debug)
        self.assertEqual(req.retraction_count, 0 if abort_before_pause else 1)
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(scheduler._engine_paused, abort_before_pause)


if __name__ == "__main__":
    unittest.main()
