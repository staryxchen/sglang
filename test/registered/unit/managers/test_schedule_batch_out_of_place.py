import dataclasses
import types
import unittest
from array import array
from collections import deque
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from sglang.srt.managers import scheduler as scheduler_module  # noqa: E402
from sglang.srt.managers.schedule_batch import (  # noqa: E402
    CaptureHiddenMode,
    FINISH_LENGTH,
    NextBatchPlan,
    Req,
    ScheduleBatch,
    split_cached_prefix_by_tier,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

AUTO_FILL_EXCLUDED_FIELDS = ["reqs"]


class TestCachedPrefixTierAttribution(unittest.TestCase):
    def test_split_cached_prefix_by_tier(self):
        cases = [
            (
                {"prefix_len": 100, "host_hit_len": 70, "storage_hit_len": 20},
                (30, 50, 20),
            ),
            (
                {
                    "prefix_len": 80,
                    "host_hit_len": 50,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 0),
            ),
            (
                {
                    "prefix_len": 90,
                    "host_hit_len": 60,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (30, 50, 10),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 70,
                    "storage_hit_len": 70,
                    "host_hit_is_storage": True,
                },
                (30, 0, 70),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 0,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                },
                (80, 0, 20),
            ),
            (
                {
                    "prefix_len": 100,
                    "host_hit_len": 0,
                    "storage_hit_len": 20,
                    "storage_hit_start": 80,
                    "host_hit_is_storage": True,
                },
                (80, 0, 20),
            ),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                self.assertEqual(split_cached_prefix_by_tier(**kwargs), expected)


def make_schedule_batch(bs: int, **overrides) -> ScheduleBatch:
    batch = ScheduleBatch(reqs=overrides.pop("reqs"))
    # init_new always sets a SpeculativeAlgorithm enum, never None.
    batch.spec_algorithm = SpeculativeAlgorithm.NONE
    for field in dataclasses.fields(ScheduleBatch):
        name = field.name
        if name in overrides or name in AUTO_FILL_EXCLUDED_FIELDS:
            continue
        annotation = str(field.type)
        if "List" in annotation or "list[" in annotation:
            setattr(batch, name, [f"{name}-{i}" for i in range(bs)])
        elif "Tensor" in annotation:
            setattr(batch, name, torch.arange(bs, dtype=torch.int64))
    for name, value in overrides.items():
        setattr(batch, name, value)
    return batch


def _snapshot_mutable_fields(batch):
    snapshot = []
    for field in dataclasses.fields(batch):
        value = getattr(batch, field.name, None)
        if isinstance(value, MagicMock):
            continue
        if isinstance(value, list):
            snapshot.append((field.name, value, list(value)))
        elif isinstance(value, torch.Tensor):
            snapshot.append((field.name, value, value.clone()))
    return snapshot


def _assert_snapshot_not_mutated(test_case, snapshot):
    for name, obj, value_copy in snapshot:
        if isinstance(obj, list):
            test_case.assertEqual(obj, value_copy, f"field {name} was mutated in place")
        else:
            test_case.assertTrue(
                torch.equal(obj, value_copy), f"field {name} was mutated in place"
            )


class _FakeReq:
    def __init__(self, rid, origin_len, output_len):
        self.rid = rid
        self.origin_input_ids = list(range(origin_len))
        self.output_ids = list(range(output_len))
        self.full_untruncated_fill_ids = list(range(origin_len + output_len))
        self.extend_end = None

    def refresh_fill_ids(self):
        self.full_untruncated_fill_ids = self.origin_input_ids + self.output_ids

    @property
    def seqlen(self):
        return len(self.origin_input_ids) + len(self.output_ids)


class TestMergeBatchOutOfPlace(unittest.TestCase):
    def test_merge_batch_rebinds_lists_without_mutating_either_side(self):
        """merge_batch must build new list objects; no field of either side may be mutated in place."""
        self_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="a"), types.SimpleNamespace(rid="b")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[1, 2],
            token_ids_logprobs=[[10], [20]],
        )
        other_batch = make_schedule_batch(
            1,
            reqs=[types.SimpleNamespace(rid="c")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=True,
            top_logprobs_nums=[3],
            token_ids_logprobs=[[30]],
        )

        self_reqs_before = self_batch.reqs
        self_top_before = self_batch.top_logprobs_nums
        self_snapshot = _snapshot_mutable_fields(self_batch)
        other_snapshot = _snapshot_mutable_fields(other_batch)

        self_batch.merge_batch(other_batch)

        self.assertEqual([r.rid for r in self_batch.reqs], ["a", "b", "c"])
        self.assertEqual(self_batch.top_logprobs_nums, [1, 2, 3])
        self.assertEqual(self_batch.token_ids_logprobs, [[10], [20], [30]])
        self.assertIsNot(self_batch.reqs, self_reqs_before)
        self.assertIsNot(self_batch.top_logprobs_nums, self_top_before)
        _assert_snapshot_not_mutated(self, self_snapshot)
        _assert_snapshot_not_mutated(self, other_snapshot)


class TestMixWithRunningOutOfPlace(unittest.TestCase):
    def test_mix_with_running_rebinds_extend_fields_without_mutating_either_side(self):
        """mix_with_running must append via rebound lists; no field of either side may be mutated in place."""
        extend_batch = make_schedule_batch(
            2,
            reqs=[types.SimpleNamespace(rid="e1"), types.SimpleNamespace(rid="e2")],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.EXTEND,
            enable_overlap=False,
            is_prefill_only=True,
            out_cache_loc=torch.arange(6, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[3, 3],
            extend_num_tokens=6,
            extend_logprob_start_lens=[0, 0],
        )
        running_batch = make_schedule_batch(
            1,
            reqs=[_FakeReq("r1", origin_len=4, output_len=2)],
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=MagicMock(),
            return_logprob=False,
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=torch.arange(6, 7, dtype=torch.int64),
            # prepare_for_decode ran: the row already counts this step's token.
            seq_lens_cpu=torch.tensor([6], dtype=torch.int64),
        )

        extend_prefix_before = extend_batch.prefix_lens
        extend_lens_before = extend_batch.extend_lens
        extend_snapshot = _snapshot_mutable_fields(extend_batch)
        running_snapshot = _snapshot_mutable_fields(running_batch)

        extend_batch.mix_with_running(running_batch)

        self.assertEqual(extend_batch.forward_mode, ForwardMode.MIXED)
        self.assertIs(extend_batch.mix_running_indices, running_batch.req_pool_indices)
        self.assertEqual([r.rid for r in extend_batch.reqs], ["e1", "e2", "r1"])
        self.assertTrue(
            torch.equal(extend_batch.out_cache_loc, torch.arange(7, dtype=torch.int64))
        )
        # The decode tail's prefix is its row length minus this step's token.
        self.assertEqual(extend_batch.prefix_lens, [0, 0, 5])
        self.assertEqual(extend_batch.extend_lens, [3, 3, 1])
        self.assertEqual(extend_batch.extend_num_tokens, 7)
        self.assertEqual(extend_batch.extend_logprob_start_lens, [0, 0, 0])
        self.assertFalse(extend_batch.is_prefill_only)
        self.assertIsNot(extend_batch.prefix_lens, extend_prefix_before)
        self.assertIsNot(extend_batch.extend_lens, extend_lens_before)
        _assert_snapshot_not_mutated(self, extend_snapshot)
        _assert_snapshot_not_mutated(self, running_snapshot)


class TestPrepareEncoderInfoExtendOutOfPlace(unittest.TestCase):
    def test_prepare_encoder_info_extend_rebinds_lens_without_mutating_old_lists(self):
        """prepare_encoder_info_extend must strip encoder tokens via rebound lists; old list objects stay intact."""
        req_with_image = types.SimpleNamespace(
            rid="img",
            multimodal_inputs=types.SimpleNamespace(num_image_tokens=2),
            prefix_len=0,
            extend_len=5,
            logprob_start_len=0,
        )
        req_text_only = types.SimpleNamespace(
            rid="txt",
            multimodal_inputs=None,
            prefix_len=0,
            extend_len=4,
            logprob_start_len=0,
        )
        batch = make_schedule_batch(
            2,
            reqs=[req_with_image, req_text_only],
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.arange(9, dtype=torch.int64),
            prefix_lens=[0, 0],
            extend_lens=[5, 4],
            extend_num_tokens=9,
            extend_logprob_start_lens=[0, 0],
            extend_input_logprob_token_ids=torch.arange(9, dtype=torch.int64),
        )

        prefix_before = batch.prefix_lens
        extend_before = batch.extend_lens
        logprob_start_before = batch.extend_logprob_start_lens
        snapshot = _snapshot_mutable_fields(batch)

        batch.prepare_encoder_info_extend(
            input_ids=[array("q", range(5)), array("q", range(4))],
            seq_lens=[5, 4],
        )

        self.assertEqual(batch.encoder_lens_cpu, [2, 0])
        self.assertEqual(batch.encoder_cached, [False, True])
        self.assertEqual(batch.extend_lens, [3, 4])
        self.assertEqual(batch.prefix_lens, [0, 0])
        self.assertEqual(batch.extend_num_tokens, 7)
        self.assertTrue(
            torch.equal(batch.out_cache_loc, torch.arange(2, 9, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.encoder_out_cache_loc, torch.arange(2, dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(batch.seq_lens_cpu, torch.tensor([3, 4], dtype=torch.int64))
        )
        self.assertTrue(
            torch.equal(
                batch.extend_input_logprob_token_ids,
                torch.arange(2, 9, dtype=torch.int64),
            )
        )
        self.assertEqual(batch.extend_logprob_start_lens, [0, 0])
        self.assertIsNot(batch.prefix_lens, prefix_before)
        self.assertIsNot(batch.extend_lens, extend_before)
        self.assertIsNot(batch.extend_logprob_start_lens, logprob_start_before)
        _assert_snapshot_not_mutated(self, snapshot)


class TestFinishedRunningAdmission(unittest.TestCase):
    def _req(self, done=False):
        req = Req.__new__(Req)
        req.rid = f"req-{id(req)}"
        req.origin_input_ids = [1]
        req.output_ids = array("q", [11] if done else [])
        req.finished_reason = FINISH_LENGTH(1) if done else None
        req.sampling_params = types.SimpleNamespace(max_new_tokens=1)
        req.beam_group = req.grammar = None
        req.return_logprob = False
        req.return_hidden_states_mode = CaptureHiddenMode.NULL
        req.inflight_middle_chunks = 0
        return req

    def _batch(self, reqs, **overrides):
        return make_schedule_batch(
            len(reqs),
            reqs=reqs,
            device="cpu",
            forward_mode=ForwardMode.EXTEND,
            model_config=types.SimpleNamespace(is_encoder_decoder=False),
            sampling_info=Mock(),
            multimodal_inputs=None,
            spec_info=overrides.pop("spec_info", None),
            is_prefill_only=overrides.pop("is_prefill_only", False),
            batch_is_full=overrides.pop("batch_is_full", False),
            **overrides,
        )

    def _scheduler(self):
        s = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
        s.scheduler_stage_metrics = None
        s.metrics_reporter = Mock()
        s.disaggregation_mode = DisaggregationMode.NULL
        s.process_pending_chunked_abort = Mock()
        s._process_hicache_events = Mock()
        s.enable_fpm = False
        s.dllm_config = None
        s.chunked_req = None
        s.enable_hisparse = False
        s.require_mlp_sync = False
        s._should_defer_prefill = Mock(return_value=False)
        s.dp_attn_adapter = Mock()
        s.dp_attn_adapter.maybe_prepare_mlp_sync_batch.side_effect = lambda b, **_: b
        s.dp_attn_adapter.maybe_convert_decode_to_extend.side_effect = lambda b: b
        s._arm_prefill_decode_interval = Mock()
        s.ngram_embedding_manager = Mock()
        s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
        s.update_running_batch = Mock(return_value=None)
        s.req_to_token_pool = Mock()
        s.req_to_token_pool.available_size.return_value = 32
        s.beam_coordinator = Mock()
        s.beam_coordinator.pending_member_rows.return_value = 0
        s.enable_skip_finishing_decode = True
        s.result_queue = deque()
        return s

    def _next(self, scheduler, running, last=None):
        with (
            patch.object(
                scheduler_module,
                "get_parallel",
                return_value=types.SimpleNamespace(pp_max_micro_batch_size=24),
            ),
            patch.object(scheduler_module, "set_schedule_time_batch"),
        ):
            return scheduler.get_next_batch_to_run(
                running_batch=running, last_batch=last
            )

    def test_finished_rows_do_not_consume_first_admission_budget(self):
        s = self._scheduler()
        reqs = [self._req(done=True) for _ in range(16)] + [
            self._req() for _ in range(8)
        ]
        spec = DFlashDraftInputV2(
            topk_p=None,
            topk_index=None,
            bonus_tokens=None,
            new_seq_lens=None,
            hidden_states=None,
            future_indices=torch.arange(24),
            nxt_kv_lens_cpu=torch.arange(24, dtype=torch.int32),
        )
        running = self._batch(reqs, spec_info=spec, batch_is_full=True)
        queued = running.copy()
        s.result_queue.append((queued, Mock()))
        candidate = self._batch([self._req() for _ in range(8)])

        def admit(active):
            self.assertEqual(active.reqs, reqs[16:])
            self.assertFalse(active.batch_is_full)
            self.assertEqual(
                s.get_num_allocatable_reqs(len(active.reqs), running_batch=active), 16
            )
            return NextBatchPlan(batch_to_run=candidate, running_batch=active)

        s.get_new_batch_prefill = Mock(side_effect=admit)
        plan = self._next(s, running)
        self.assertIs(plan.batch_to_run, candidate)
        s.get_new_batch_prefill.assert_called_once()
        s.update_running_batch.assert_not_called()
        torch.testing.assert_close(running.req_pool_indices, torch.arange(16, 24))
        torch.testing.assert_close(running.seq_lens, torch.arange(16, 24))
        torch.testing.assert_close(spec.future_indices, torch.arange(16, 24))
        torch.testing.assert_close(
            spec.nxt_kv_lens_cpu, torch.arange(16, 24, dtype=torch.int32)
        )
        self.assertEqual(spec.nxt_kv_lens_sum, sum(range(16, 24)))
        self.assertEqual(len(queued.reqs), 24)
        self.assertEqual(len(s.result_queue), 1)
        self.assertTrue(all(not req.finished() for req in reqs[16:]))
        s.req_to_token_pool.free.assert_not_called()

    def test_empty_finished_batch_is_replaced_before_merge(self):
        s = self._scheduler()
        running = self._batch([self._req(done=True) for _ in range(8)])
        running.merge_batch = Mock(
            side_effect=AssertionError("stale batch must not merge")
        )
        last = self._batch([self._req() for _ in range(8)], is_prefill_only=True)
        s.get_new_batch_prefill = Mock(
            side_effect=lambda active: NextBatchPlan(
                batch_to_run=None, running_batch=active
            )
        )
        plan = self._next(s, running, last)
        self.assertIs(plan.running_batch, last)
        self.assertTrue(last.is_prefill_only)
        running.merge_batch.assert_not_called()
        s.update_running_batch.assert_not_called()

    def test_continuous_prefills_do_not_accumulate_finished_rows(self):
        s = self._scheduler()
        running = self._batch([])
        last = None
        for step in range(9):
            with self.subTest(step=step):
                candidate = self._batch([self._req() for _ in range(8)])

                def admit(active):
                    self.assertLessEqual(len(active.reqs), 8)
                    self.assertGreaterEqual(
                        s.get_num_allocatable_reqs(
                            len(active.reqs), running_batch=active
                        ),
                        8,
                    )
                    return NextBatchPlan(batch_to_run=candidate, running_batch=active)

                s.get_new_batch_prefill = Mock(side_effect=admit)
                plan = self._next(s, running, last)
                self.assertIs(plan.batch_to_run, candidate)
                if last is not None:
                    for req in last.reqs:
                        req.output_ids.append(11)
                        req.finished_reason = FINISH_LENGTH(1)
                running, last = plan.running_batch, candidate
        s.update_running_batch.assert_not_called()

    def test_cleanup_does_not_override_physical_slot_limit(self):
        s = self._scheduler()
        s.req_to_token_pool.available_size.return_value = 0
        running = self._batch([self._req(done=True), self._req()], batch_is_full=True)

        def admit(active):
            self.assertEqual(len(active.reqs), 1)
            self.assertEqual(
                s.get_num_allocatable_reqs(len(active.reqs), running_batch=active), 0
            )
            return NextBatchPlan(batch_to_run=None, running_batch=active)

        s.get_new_batch_prefill = Mock(side_effect=admit)
        plan = self._next(s, running)
        self.assertIsNone(plan.batch_to_run)
        s.req_to_token_pool.free.assert_not_called()

    def test_inflight_last_output_is_not_filtered_before_admission(self):
        s = self._scheduler()
        running = self._batch([self._req() for _ in range(8)], batch_is_full=True)
        s.result_queue.append((running.copy(), Mock()))
        original_rows = running.req_pool_indices
        running.filter_batch = Mock(wraps=running.filter_batch)
        s.get_new_batch_prefill = Mock(
            side_effect=lambda active: NextBatchPlan(
                batch_to_run=None, running_batch=active
            )
        )
        self._next(s, running)
        self.assertEqual(len(running.reqs), 8)
        self.assertTrue(
            all(req.next_output_finishes_by_length() for req in running.reqs)
        )
        self.assertTrue(running.batch_is_full)
        self.assertIs(running.req_pool_indices, original_rows)
        running.filter_batch.assert_not_called()

    def test_finished_middle_chunk_keeps_queued_result_accounting(self):
        s = self._scheduler()
        req = self._req(done=True)
        req.inflight_middle_chunks = 1
        running = self._batch([req])
        queued = running.copy()
        s.result_queue.append((queued, Mock()))
        s.get_new_batch_prefill = Mock(
            side_effect=lambda active: NextBatchPlan(
                batch_to_run=None, running_batch=active
            )
        )
        plan = self._next(s, running)
        self.assertTrue(plan.running_batch.is_empty())
        self.assertEqual(queued.reqs, [req])
        self.assertEqual(req.inflight_middle_chunks, 1)
        self.assertEqual(len(s.result_queue), 1)
        s.req_to_token_pool.free.assert_not_called()


if __name__ == "__main__":
    unittest.main()
