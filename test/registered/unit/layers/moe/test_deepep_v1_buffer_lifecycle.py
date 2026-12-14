import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.token_dispatcher import deepep
from sglang.srt.layers.moe.utils import DeepEPMode
from sglang.srt.runtime_context import get_resources, reset_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class FakeGroup:
    def size(self):
        return 8


class FakeBuffer:
    instances = []

    @staticmethod
    def get_low_latency_rdma_size_hint(*args):
        return 4096

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.low_latency_mode = kwargs["low_latency_mode"]
        self.cleans = []
        self.instances.append(self)

    def clean_low_latency_buffer(self, *args):
        self.cleans.append(args)


class TestDeepEPV1Buffers(unittest.TestCase):
    def setUp(self):
        reset_context()
        FakeBuffer.instances = []
        self.patches = [
            patch.object(deepep, "Buffer", FakeBuffer, create=True),
            patch.object(deepep, "_is_npu", False),
            patch.object(deepep, "_set_nvshmem_qp_depth"),
            patch.object(deepep, "_is_mnnvl_fabric_supported", return_value=False),
            patch.object(
                deepep, "get_platform", return_value=SimpleNamespace(is_sm120=True)
            ),
            patch.object(deepep, "get_cuda_version", return_value=(13, 0)),
            patch.object(
                deepep.torch.cuda,
                "get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=110),
            ),
        ]
        for p in self.patches:
            p.start()
        self.group = FakeGroup()

    def tearDown(self):
        reset_context()
        for p in reversed(self.patches):
            p.stop()

    def get(self, **overrides):
        args = dict(
            group=self.group,
            hidden_size=5120,
            param_bytes=2,
            deepep_mode=DeepEPMode.LOW_LATENCY,
            num_max_dispatch_tokens_per_rank=256,
            num_experts=384,
        )
        args.update(overrides)
        return deepep.DeepEPBuffer.get_deepep_buffer(**args)

    def test_target_draft_target_reuses_correct_buffer(self):
        target = self.get()
        draft = self.get(num_experts=128)
        self.assertIsNot(target, draft)
        self.assertIs(self.get(), target)
        self.assertEqual(len(FakeBuffer.instances), 2)
        self.assertEqual(target.kwargs["num_qps_per_rank"], 48)
        self.assertEqual(draft.kwargs["num_qps_per_rank"], 16)
        self.assertFalse(target.kwargs["allow_nvlink_for_low_latency_mode"])

    def test_all_constructor_geometry_is_keyed(self):
        self.get()
        for values in (
            {"group": FakeGroup()},
            {"hidden_size": 4096},
            {"param_bytes": 1},
            {"num_max_dispatch_tokens_per_rank": 128},
            {"num_experts": 128},
        ):
            self.get(**values)
        entries = get_resources().buffers["deepep_ep_states"]
        self.assertEqual(len(entries), 6)
        self.assertIs(next(iter(entries))[0], self.group)

    def test_mode_switch_cleans_only_selected_entry(self):
        target = self.get()
        deepep.DeepEPBuffer.set_dispatch_mode_as_normal()
        draft = self.get(num_experts=128)
        deepep.DeepEPBuffer.set_dispatch_mode_as_low_latency()
        self.assertEqual(draft.cleans, [])
        self.assertIs(self.get(), target)
        deepep.DeepEPBuffer.set_dispatch_mode_as_low_latency()
        self.assertEqual(target.cleans, [(256, 5120, 384)])
        self.assertEqual(draft.cleans, [])

    def test_graph_mode_switch_cleans_all_entries_without_changing_active(self):
        target = self.get()
        draft = self.get(num_experts=128)
        active = deepep.DeepEPBuffer._state()
        deepep.DeepEPBuffer.set_dispatch_mode(DeepEPMode.NORMAL)
        deepep.DeepEPBuffer.set_dispatch_mode(DeepEPMode.LOW_LATENCY)
        self.assertEqual(target.cleans, [(256, 5120, 384)])
        self.assertEqual(draft.cleans, [(256, 5120, 128)])
        self.assertIs(deepep.DeepEPBuffer._state(), active)
        deepep.DeepEPBuffer.set_dispatch_mode(DeepEPMode.LOW_LATENCY)
        self.assertEqual(len(target.cleans), 1)
        self.assertEqual(len(draft.cleans), 1)

    def test_graph_mode_switch_without_buffers(self):
        deepep.DeepEPBuffer.set_dispatch_mode(DeepEPMode.LOW_LATENCY)
        self.assertNotIn("deepep_ep_states", get_resources().buffers)

    def test_failed_constructor_does_not_replace_active_entry(self):
        target = self.get()
        with patch.object(deepep, "Buffer") as failing:
            failing.get_low_latency_rdma_size_hint.return_value = 4096
            failing.side_effect = RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "failed"):
                self.get(num_experts=128)
        self.assertEqual(len(get_resources().buffers["deepep_ep_states"]), 1)
        self.assertIs(deepep.DeepEPBuffer._state().buffer, target)
        self.assertIs(self.get(), target)

    def test_empty_state_cleanup_is_safe(self):
        deepep.DeepEPBuffer.clean_buffer()

    def test_ll_capacity_checks_expanded_rows_before_communication(self):
        impl = object.__new__(deepep._DeepEPDispatcherImplLowLatency)
        impl.num_max_dispatch_tokens_per_rank = 4
        with patch.object(impl, "_get_buffer") as get_buffer:
            with self.assertRaisesRegex(ValueError, "per-rank buffer capacity"):
                impl.dispatch_a(torch.empty(5, 128), None)
            get_buffer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
