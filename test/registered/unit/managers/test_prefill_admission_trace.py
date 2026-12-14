import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
TRACE_LOG = "sglang.srt.managers.scheduler_components.prefill_admission_trace"


class TestPrefillAdmissionTrace(CustomTestCase):
    def scheduler(self, *requests):
        s = Scheduler.__new__(Scheduler)
        s.log_prefill_admission = True
        s._admission_scan_seq = 0
        s.forward_ct = 17
        s.prefill_delayer = None
        s.grammar_manager = Mock()
        s.grammar_manager.has_waiting_grammars.return_value = False
        s.enable_priority_preemption = s.is_hybrid_swa = False
        s.enable_flexkv = False
        s.tree_cache = Mock(
            buffer_pipeline=None, flexkv_prefetch_window=None, cpu_prefix_probe=None
        )
        s.chunked_req = None
        s.waiting_queue = list(requests)
        return s

    def test_multiple_scans_without_a_forward_keep_their_own_outcomes(self):
        head = SimpleNamespace(time_stats=SimpleNamespace(wait_queue_entry_time=1.0))
        s = self.scheduler(head)
        running = ScheduleBatch(reqs=[object()], batch_is_full=True)
        with self.assertLogs(TRACE_LOG) as records:
            self.assertIsNone(s.get_new_batch_prefill(running).batch_to_run)
            running.batch_is_full = False
            s.waiting_queue.clear()
            self.assertIsNone(s.get_new_batch_prefill(running).batch_to_run)
        self.assertIn(
            "scan=1 after_fct=17 queue=1 visited=0 admitted=0", records.output[0]
        )
        self.assertIn("stop=batch_full", records.output[0])
        self.assertIn(
            "scan=2 after_fct=17 queue=0 visited=0 admitted=0", records.output[1]
        )
        self.assertIn(
            "head_wait_ms=None skips=none stop=queue_empty", records.output[1]
        )
        s.log_prefill_admission = False
        with self.assertNoLogs(TRACE_LOG):
            s.get_new_batch_prefill(running)
        self.assertEqual(s._admission_scan_seq, 2)

    def test_prefetch_skip_then_slot_limit_does_not_count_unvisited_rows(self):
        reqs = [Mock(beam_group=None, token_indices_to_pool=None) for _ in range(3)]
        for req in reqs:
            req.time_stats.wait_queue_entry_time = 0.0
        s = self.scheduler(*reqs)
        s.min_free_slots_delayer = None
        s.get_num_allocatable_reqs = Mock(side_effect=[4, 4, 0])
        s.processed_tokens_counter = 0
        s.policy = Mock()
        s.chunked_prefill_size = 2048
        s._prefetch_starved_tokens = 0
        s.tp_worker = Mock()
        adder = Mock(can_run_list=[], preempt_list=[])
        s.req_to_token_pool = SimpleNamespace(mamba_allocator=None)
        s.get_prefill_adder_class = lambda: lambda *args, **kwargs: adder
        s.page_size = 128
        s.tree_cache.has_uncommitted_restore.return_value = False
        s.tree_cache.check_prefetch_progress.return_value = False
        s.token_to_kv_pool_allocator = Mock()
        s.new_token_ratio_tracker = Mock(current=0.5)
        s.max_prefill_tokens = s.max_prefill_bs = s.max_running_requests = 16
        s.is_mixed_chunk = s.enable_lora = s.enable_lmcache = False
        s.priority_scheduling_preemption_threshold = 0
        s.dllm_config = None
        s.enable_hicache_storage = True
        s.disaggregation_mode = None
        with (
            patch.object(
                scheduler_module,
                "get_schedule",
                return_value=Mock(prefill_max_requests=None),
            ),
            self.assertLogs(TRACE_LOG) as records,
        ):
            self.assertIsNone(
                s.get_new_batch_prefill(ScheduleBatch(reqs=[])).batch_to_run
            )
        self.assertIn("queue=3 visited=2 admitted=0", records.output[0])
        self.assertIn("skips=prefetch:1 stop=batch_full", records.output[0])
        self.assertEqual(list(s.waiting_queue), reqs)


if __name__ == "__main__":
    unittest.main()
