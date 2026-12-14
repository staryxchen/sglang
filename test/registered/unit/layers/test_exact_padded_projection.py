import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.dsv4 import exact_padded_projection as projection
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class LocalCPProjectionAdmissionTest(CustomTestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.selector = projection.LocalCPProjection()
        self.layer = SimpleNamespace(layer_id=2, compress_ratio=2, compressor=object())
        self.x = SimpleNamespace(
            ndim=2, shape=(4024, 5120), dtype=torch.bfloat16, is_cuda=True
        )
        self.x.contiguous = lambda: self.x
        self.batch = SimpleNamespace(
            attn_cp_metadata=InterleaveContextParallelMetadata(total_seq_lens=32153),
            forward_mode=ForwardMode.EXTEND,
        )
        self.output = (torch.ones(2, 2), torch.zeros(2, 2))
        self.local = self.stack.enter_context(
            patch.object(projection, "_local_projection", return_value=self.output)
        )
        for owner, name in (
            (torch.cuda, "Event"),
            (torch.cuda, "synchronize"),
            (torch.distributed, "all_reduce"),
            (torch.distributed, "all_gather_object"),
        ):
            self.stack.enter_context(
                patch.object(owner, name, side_effect=AssertionError(name))
            )

    def project(self, total=32153, global_rows=None):
        return self.selector.project(
            self.layer,
            self.x,
            self.batch,
            total,
            total if global_rows is None else global_rows,
        )

    def test_first_and_repeated_calls_execute_once(self):
        for _ in range(3):
            self.assertIs(self.project(), self.output)
        self.assertEqual(self.local.call_count, 3)

    def test_unseen_irregular_length_needs_no_table(self):
        self.batch.attn_cp_metadata.total_seq_lens = 32154
        self.assertIs(self.project(32154), self.output)

    def test_small_input_has_no_tuning_threshold(self):
        self.batch.attn_cp_metadata.total_seq_lens = 31
        self.x.shape = (4, 5120)
        self.assertIs(self.project(31), self.output)

    def test_zero_local_rows_still_participate_in_gather(self):
        self.batch.attn_cp_metadata.total_seq_lens = 1
        self.x.shape = (0, 5120)
        self.assertIs(self.project(1), self.output)

    def test_uneven_interleave_rows_supported(self):
        self.batch.attn_cp_metadata.per_rank_actual_token = [4020] + [4019] * 7
        self.x.shape = (4019, 5120)
        self.assertIs(self.project(), self.output)

    def test_tail_remapping_not_changed(self):
        self.batch.attn_cp_metadata.gather_index = torch.arange(5)
        self.assertIsNone(self.project())
        self.local.assert_not_called()

    def test_non_extend_not_changed(self):
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE):
            self.batch.forward_mode = mode
            self.assertIsNone(self.project())
        self.local.assert_not_called()

    def test_other_ratio_and_other_layout_not_changed(self):
        self.layer.compress_ratio = 4
        self.assertIsNone(self.project())
        self.layer.compress_ratio = 2
        self.batch.attn_cp_metadata = SimpleNamespace(total_seq_lens=32153)
        self.assertIsNone(self.project())

    def test_inconsistent_global_rows_not_changed(self):
        self.assertIsNone(self.project(global_rows=32256))
        self.local.assert_not_called()

    def test_input_contract_fails_not_silently_different_collective(self):
        self.x.dtype = torch.float32
        with self.assertRaises(ValueError):
            self.project()
        self.local.assert_not_called()

    def test_capture_uses_same_path(self):
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            self.assertIs(self.project(), self.output)


class LocalCPProjectionPacketTest(CustomTestCase):
    def test_ratio2_one_fused_gemm_one_narrow_gather_no_cat(self):
        x = torch.randn(7, 5120, dtype=torch.bfloat16)
        packet = torch.randn(7, 1024, dtype=torch.float32)
        full = torch.randn(16, 1024, dtype=torch.float32)
        comp = SimpleNamespace(
            compress_ratio=2,
            use_fused_gate=True,
            project_fused=Mock(return_value=packet),
        )
        with (
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(
                torch, "cat", side_effect=AssertionError("redundant packet copy")
            ),
            patch.object(torch, "zeros", side_effect=AssertionError("global padding")),
            patch.object(
                projection, "cp_materialize_global_token_order", return_value=full
            ) as gather,
        ):
            kv, score = projection._local_projection(comp, x, object(), 13)
        comp.project_fused.assert_called_once_with(x)
        self.assertIs(gather.call_args.args[0], packet)
        gather.assert_called_once()
        torch.testing.assert_close(kv, full[:13, :512], rtol=0, atol=0)
        torch.testing.assert_close(score, full[:13, 512:], rtol=0, atol=0)
        self.assertEqual(kv.stride(), (1024, 1))
        self.assertEqual(
            kv.untyped_storage().data_ptr(), score.untyped_storage().data_ptr()
        )

    def test_ratio1_one_fp32_gemm_final_bf16_cast_no_gate(self):
        x = torch.randn(7, 5120, dtype=torch.bfloat16)
        weight = torch.randn(512, 5120, dtype=torch.bfloat16)
        projection_fp32 = torch.randn(7, 512, dtype=torch.float32)
        full = torch.randn(16, 512, dtype=torch.bfloat16)
        comp = SimpleNamespace(
            compress_ratio=1,
            wkv=Mock(weight=weight, side_effect=AssertionError("BF16-output GEMM")),
        )
        with (
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(torch, "mm", return_value=projection_fp32) as mm,
            patch.object(
                projection, "cp_materialize_global_token_order", return_value=full
            ) as gather,
        ):
            kv, score = projection._local_projection(comp, x, object(), 13)
        mm.assert_called_once()
        self.assertIs(mm.call_args.args[0], x)
        torch.testing.assert_close(mm.call_args.args[1], weight.t(), rtol=0, atol=0)
        self.assertEqual(mm.call_args.kwargs, {"out_dtype": torch.float32})
        comp.wkv.assert_not_called()
        gather.assert_called_once()
        packet = gather.call_args.args[0]
        self.assertEqual(packet.dtype, torch.bfloat16)
        self.assertEqual(tuple(packet.shape), (7, 512))
        torch.testing.assert_close(
            packet, projection_fp32.to(torch.bfloat16), rtol=0, atol=0
        )
        self.assertIsNone(score)
        torch.testing.assert_close(kv, full[:13], rtol=0, atol=0)

    def test_ratio1_repeats_do_not_change_process_precision(self):
        x = torch.randn(7, 5120, dtype=torch.bfloat16)
        comp = SimpleNamespace(
            compress_ratio=1,
            wkv=SimpleNamespace(weight=torch.randn(512, 5120, dtype=torch.bfloat16)),
        )
        output = torch.randn(7, 512, dtype=torch.float32)
        backend = torch.backends.cuda.matmul
        original = backend.allow_bf16_reduced_precision_reduction
        try:
            for allowed in (False, True):
                backend.allow_bf16_reduced_precision_reduction = allowed
                with (
                    self.subTest(allowed=allowed),
                    patch.object(torch.cuda, "current_stream", return_value=None),
                    patch.object(torch, "mm", return_value=output) as mm,
                    patch.object(
                        projection,
                        "cp_materialize_global_token_order",
                        side_effect=lambda packet, *args: packet,
                    ) as gather,
                ):
                    for _ in range(3):
                        kv, score = projection._local_projection(comp, x, object(), 7)
                        self.assertIsNone(score)
                        self.assertEqual(kv.dtype, torch.bfloat16)
                        self.assertEqual(
                            backend.allow_bf16_reduced_precision_reduction,
                            allowed,
                        )
                    self.assertEqual(mm.call_count, 3)
                    self.assertEqual(gather.call_count, 3)
        finally:
            backend.allow_bf16_reduced_precision_reduction = original

    def test_ratio1_empty_local_rows_still_gather_bf16_packet(self):
        comp = SimpleNamespace(
            compress_ratio=1,
            wkv=SimpleNamespace(weight=torch.empty(512, 5120, dtype=torch.bfloat16)),
        )
        x = torch.empty(0, 5120, dtype=torch.bfloat16)
        with (
            patch.object(torch.cuda, "current_stream", return_value=None),
            patch.object(torch, "mm", return_value=torch.empty(0, 512)) as mm,
            patch.object(
                projection,
                "cp_materialize_global_token_order",
                return_value=torch.zeros(1, 512, dtype=torch.bfloat16),
            ) as gather,
        ):
            kv, _ = projection._local_projection(comp, x, object(), 1)
        mm.assert_called_once()
        gather.assert_called_once()
        self.assertEqual(tuple(gather.call_args.args[0].shape), (0, 512))
        self.assertEqual(gather.call_args.args[0].dtype, torch.bfloat16)
        self.assertEqual(tuple(kv.shape), (1, 512))

    def test_ratio2_unsupported_weight_layout_rejected(self):
        comp = SimpleNamespace(compress_ratio=2, use_fused_gate=False)
        with self.assertRaisesRegex(ValueError, "fused KV/score"):
            projection._local_projection(comp, torch.zeros(1, 5120), object(), 1)

    def test_sm120_default_weight_layout_is_fused(self):
        with patch(
            "sglang.srt.layers.attention.dsv4.dsv41_sparse.fused_low_ratio_compress_supported",
            return_value=True,
        ):
            c2 = DeepseekV41Compressor(64, 16, 2, 1e-6)
            c1 = DeepseekV41Compressor(64, 16, 1, 1e-6)
        self.assertTrue(c2.use_fused_gate)
        self.assertEqual(tuple(c2.wkv_gate.weight.shape), (32, 64))
        self.assertFalse(c1.use_fused_gate)
        self.assertEqual(tuple(c1.wkv.weight.shape), (16, 64))
        self.assertFalse(hasattr(c1, "wkv_gate"))


if __name__ == "__main__":
    unittest.main()
