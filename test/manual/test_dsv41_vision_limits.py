"""CPU checks for V4.1 image sizing and startup limits.

Run: python3 test/manual/test_dsv41_vision_limits.py
"""

import ast
import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"
SPEC = importlib.util.spec_from_file_location(
    "dsv41_vision_limits", ROOT / "arg_groups/dsv41_vision.py"
)
LIMITS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LIMITS)


def load_nodes(path, names, env):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [n for n in tree.body if getattr(n, "name", None) in names]
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future] + nodes, type_ignores=[])
    )
    exec(compile(module, str(path), "exec"), env)


class VisionLimitTests(unittest.TestCase):
    def setUp(self):
        self.model = NS(
            vision_max_n_token=1024,
            vision_downsample_ratio=3,
            vision_patch_size=14,
            vision_max_wh_ratio=None,
            vision_min_pixels=295936,
        )
        self.mm = NS(
            dsv41_vision_batch_max_patches=225792,
            dsv41_vision_target_patches_per_rank=7056,
        )

    def test_resize_extreme_shapes_stays_below_limit(self):
        env = {"math": math}
        load_nodes(
            "multimodal/deepseek_v41_image_processing.py",
            {
                "num_image_tokens",
                "llm_grid",
                "solve_resize_ratio",
                "safe_resize",
                "plan_image_grid",
            },
            env,
        )
        bound = LIMITS.max_dsv41_image_patches(self.model)
        peak = 0
        for width in (1, 14, 588, 16384, 10000000):
            for height in (1, 14, 588, 16384, 10000000):
                with self.subTest(width=width, height=height):
                    lh, lw, h, w = env["plan_image_grid"](width, height, self.model)
                    patches = (h // 14) * (w // 14)
                    self.assertLessEqual(env["num_image_tokens"](lh, lw), 1024)
                    self.assertLessEqual(patches, bound)
                    peak = max(peak, patches)
        self.assertEqual(peak, bound)  # The unrestricted very-wide bound is tight.

    def test_fixed_default_requires_override_for_larger_model(self):
        self.model.vision_max_n_token = 32768
        bound = LIMITS.max_dsv41_image_patches(self.model)
        with self.assertRaisesRegex(ValueError, "explicitly set"):
            LIMITS.resolve_dsv41_vision_limits(self.model, self.mm)
        self.assertEqual(self.mm.dsv41_vision_batch_max_patches, 225792)
        self.mm.dsv41_vision_batch_max_patches = bound
        self.assertEqual(
            LIMITS.resolve_dsv41_vision_limits(self.model, self.mm), (bound, 7056)
        )

    def test_explicit_override_and_disable_prefetch(self):
        self.mm.dsv41_vision_batch_max_patches = 32768
        self.mm.dsv41_vision_target_patches_per_rank = 0
        self.assertEqual(
            LIMITS.resolve_dsv41_vision_limits(self.model, self.mm), (32768, 0)
        )

    def test_invalid_caps_and_targets_rejected(self):
        for cap, target in (
            (0, 0),
            (-1, 0),
            (9188, 7056),
            (32768, -1),
            (32768, 32769),
            (32768.5, 7056),
            (True, 0),
        ):
            with self.subTest(cap=cap, target=target):
                self.mm.dsv41_vision_batch_max_patches = cap
                self.mm.dsv41_vision_target_patches_per_rank = target
                with self.assertRaises(ValueError):
                    LIMITS.resolve_dsv41_vision_limits(self.model, self.mm)


if __name__ == "__main__":
    unittest.main()
