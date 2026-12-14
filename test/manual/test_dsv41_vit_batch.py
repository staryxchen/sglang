"""CPU checks for packed V4.1 ViT with the production SDPA attention path.

Run: python3 test/manual/test_dsv41_vit_batch.py
AST loading avoids ROCm runtime imports. The actual ViT, VisionAttention.forward,
metadata builder and SDPA backend execute; distributed linear initialization and
RMSNorm are replaced with their ordinary Torch equivalents.
"""

import ast
import copy
import dataclasses
import math
import unittest
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"


def definitions(path, names):
    parsed = ast.parse((ROOT / path).read_text())
    return [copy.deepcopy(n) for n in parsed.body if getattr(n, "name", None) in names]


def install(env, nodes):
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__",
                names=[ast.alias(name="annotations")],
                level=0,
            )
        ]
        + nodes,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), "<production>", "exec"), env)


class TupleLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class TorchRMSNorm(nn.Module):
    def __init__(self, dim, eps, weight_dtype, force_native):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=weight_dtype))
        self.eps = eps

    def forward(self, x):
        return (
            x.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
            * self.weight
        ).to(x.dtype)


def load_vit():
    env = dict(
        torch=torch,
        nn=nn,
        F=F,
        math=math,
        dataclasses=dataclasses,
        lru_cache=lru_cache,
        RMSNorm=TorchRMSNorm,
        get_exec=lambda: NS(deterministic=NS(rl_on_policy_target=None)),
    )
    vision_path = "layers/attention/vision.py"
    install(
        env,
        definitions(
            vision_path,
            {
                "VisionAttentionMetadata",
                "prepare_vision_attention_metadata",
                "VisionSdpaAttention",
            },
        ),
    )

    class CPUVisionAttention(nn.Module):
        def __init__(
            self,
            embed_dim,
            num_heads,
            projection_size,
            use_qkv_parallel,
            use_data_parallel,
            customized_position_embedding_applier,
            flatten_batch=False,
        ):
            super().__init__()
            assert use_qkv_parallel and use_data_parallel
            self.num_attention_heads_per_partition = num_heads
            self.num_attention_kv_heads_per_partition = num_heads
            self.head_size = embed_dim // num_heads
            self.q_size = self.kv_size = embed_dim
            self.use_qkv_parallel = True
            self.pass_strided_qkv = False
            self.qk_normalization = self.qk_normalization_by_head_size = False
            self.customized_position_embedding_applier = (
                customized_position_embedding_applier
            )
            self.qkv_proj = TupleLinear(embed_dim, 3 * embed_dim)
            self.proj = TupleLinear(embed_dim, embed_dim)
            self.qkv_backend = env["VisionSdpaAttention"](
                head_dim=self.head_size,
                num_heads=num_heads,
                num_kv_heads=num_heads,
                flatten_batch=flatten_batch,
            )
            self.softmax_scale = None
            self.sinks = None

    base = definitions(vision_path, {"VisionAttention"})[0]
    forward = next(n for n in base.body if getattr(n, "name", None) == "forward")
    install(env, [forward])
    CPUVisionAttention.forward = env.pop("forward")
    env["VisionAttention"] = CPUVisionAttention
    source = ast.parse((ROOT / "models/deepseek_v41_vit.py").read_text())
    install(
        env,
        [n for n in source.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))],
    )
    return env


class PackedVisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = load_vit()

    def setUp(self):
        torch.manual_seed(31415)
        args = NS(
            vision_patch_size=2,
            vision_dim=16,
            vision_n_heads=2,
            vision_inter_dim=24,
            vision_n_layers=2,
            vision_rope_theta=10000.0,
            vision_downsample_ratio=3,
            dim=20,
        )
        self.model = self.env["ViT"](args).eval()
        self.aligner = self.env["Aligner"](args).eval()
        self.shapes = [(2, 3), (3, 2), (1, 5)]
        self.patches = [torch.randn(h * w, 3, 2, 2) for h, w in self.shapes]

    @torch.inference_mode()
    def test_variable_images_match_independent_encoding_and_alignment(self):
        packed = self.model.forward_batch(self.patches, self.shapes)
        for patches, shape, output in zip(self.patches, self.shapes, packed):
            expected = self.model(patches, *shape)
            torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
            torch.testing.assert_close(
                self.aligner(output, *shape),
                self.aligner(expected, *shape),
                atol=2e-6,
                rtol=2e-5,
            )

    @torch.inference_mode()
    def test_changing_one_image_cannot_change_other_images(self):
        before = self.model.forward_batch(self.patches, self.shapes)
        changed = list(self.patches)
        changed[1] = changed[1] * 7 + 10
        after = self.model.forward_batch(changed, self.shapes)
        torch.testing.assert_close(before[0], after[0], atol=0, rtol=0)
        torch.testing.assert_close(before[2], after[2], atol=0, rtol=0)
        self.assertGreater((before[1] - after[1]).abs().max().item(), 0.1)

    @torch.inference_mode()
    def test_reordering_images_preserves_per_image_positions(self):
        before = self.model.forward_batch(self.patches, self.shapes)
        order = [2, 0, 1]
        after = self.model.forward_batch(
            [self.patches[i] for i in order], [self.shapes[i] for i in order]
        )
        for output, i in zip(after, order):
            torch.testing.assert_close(output, before[i], atol=2e-6, rtol=2e-5)

    @torch.inference_mode()
    def test_singleton_uses_same_forward(self):
        actual = self.model.forward_batch(self.patches[:1], self.shapes[:1])
        self.assertEqual(len(actual), 1)
        torch.testing.assert_close(
            actual[0], self.model(self.patches[0], *self.shapes[0]), atol=0, rtol=0
        )

    def test_invalid_grids_fail_before_projection(self):
        cases = [
            ([], []),
            (self.patches[:1], self.shapes),
            (self.patches[:1], [(0, 6)]),
            (self.patches[:1], [(-2, -3)]),
            (self.patches[:1], [(2, 4)]),
        ]
        for patches, shapes in cases:
            with self.subTest(shapes=shapes), self.assertRaises(ValueError):
                self.model.forward_batch(patches, shapes)


if __name__ == "__main__":
    unittest.main()
