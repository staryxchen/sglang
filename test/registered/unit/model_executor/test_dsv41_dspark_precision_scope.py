"""CPU scope lifetime and eligibility tests; GPU numerics live under kernels/."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from sglang.srt.model_executor.runner.dsv41_dspark_verify_precision import (
    DSparkVerifyMatmulMode,
    dsv41_target_matmul_context,
    is_dsv41_target_precision_active,
)
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSparkVerifyPrecision(CustomTestCase):
    def test_nested_scope_restores_state_after_operator_error(self):
        self.assertFalse(is_dsv41_target_precision_active())
        mode = DSparkVerifyMatmulMode()
        with mode:
            self.assertTrue(is_dsv41_target_precision_active())
            with self.assertRaises(RuntimeError):
                with mode:
                    self.assertTrue(is_dsv41_target_precision_active())
                    torch.mm(torch.ones(2, 3), torch.ones(4, 2))
            self.assertTrue(is_dsv41_target_precision_active())
            with DSparkVerifyMatmulMode():
                self.assertTrue(is_dsv41_target_precision_active())
            self.assertTrue(is_dsv41_target_precision_active())
        self.assertFalse(is_dsv41_target_precision_active())
        # The same object can be reused after unwinding.
        with mode:
            self.assertTrue(is_dsv41_target_precision_active())
        self.assertFalse(is_dsv41_target_precision_active())

    def test_outer_exception_resets_scope(self):
        with self.assertRaisesRegex(ValueError, "forward failed"):
            with DSparkVerifyMatmulMode():
                raise ValueError("forward failed")
        self.assertFalse(is_dsv41_target_precision_active())

    def test_scope_is_thread_local(self):
        with DSparkVerifyMatmulMode(), ThreadPoolExecutor(max_workers=1) as executor:
            self.assertFalse(executor.submit(is_dsv41_target_precision_active).result())
            self.assertTrue(is_dsv41_target_precision_active())
        self.assertFalse(is_dsv41_target_precision_active())

    def test_cpu_operations_pass_through(self):
        generator = torch.Generator().manual_seed(1104)
        x = torch.randn(17, 64, generator=generator)
        weight = torch.randn(64, 32, generator=generator)
        bias = torch.randn(17, 32, generator=generator)
        expected = torch.addmm(bias, x, weight, alpha=0.5, beta=0.75)
        with DSparkVerifyMatmulMode():
            actual = torch.addmm(bias, x, weight, alpha=0.5, beta=0.75)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def assert_eligibility(
        self,
        mode,
        algorithm,
        expected,
        *,
        draft=False,
        model_type="deepseek_v41",
        device="cuda",
        sm120=True,
        topology=(1, 8, 8, 8),
    ):
        runner = SimpleNamespace(
            is_draft_worker=draft,
            spec_algorithm=algorithm,
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type=model_type)
            ),
        )
        # No CUDA allocation is needed to test the selector's device boundary.
        batch = SimpleNamespace(
            forward_mode=mode,
            input_ids=SimpleNamespace(device=torch.device(device)),
        )
        with (
            get_parallel().override(
                pp_size=topology[0],
                tp_size=topology[1],
                attn_cp_size=topology[2],
                moe_ep_size=topology[3],
                attn_tp_size=topology[1] // topology[2],
                attn_dp_size=1,
                moe_tp_size=topology[1] // topology[3],
                moe_dp_size=1,
            ),
            override_platform(is_sm120=sm120),
        ):
            with dsv41_target_matmul_context(runner, batch):
                self.assertEqual(is_dsv41_target_precision_active(), expected)
            self.assertFalse(is_dsv41_target_precision_active())

    def test_forward_mode_and_algorithm_eligibility(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        for mode in ForwardMode:
            for algorithm in [None, *SpeculativeAlgorithm]:
                expected = (
                    mode == ForwardMode.DECODE
                    and algorithm
                    in (None, SpeculativeAlgorithm.NONE, SpeculativeAlgorithm.DSPARK)
                ) or (
                    mode == ForwardMode.TARGET_VERIFY
                    and algorithm == SpeculativeAlgorithm.DSPARK
                )
                with self.subTest(mode=mode, algorithm=algorithm):
                    self.assert_eligibility(mode, algorithm, expected)

    def test_platform_topology_model_and_draft_exclusions(self):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        exclusions = [
            {"draft": True},
            {"model_type": "deepseek_v3"},
            {"model_type": None},
            {"device": "cpu"},
            {"sm120": False},
            {"topology": (2, 8, 8, 8)},
            {"topology": (1, 16, 8, 8)},
            {"topology": (1, 8, 4, 8)},
            {"topology": (1, 8, 8, 4)},
        ]
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            for exclusion in exclusions:
                with self.subTest(mode=mode, exclusion=exclusion):
                    self.assert_eligibility(
                        mode, SpeculativeAlgorithm.DSPARK, False, **exclusion
                    )


if __name__ == "__main__":
    unittest.main()
