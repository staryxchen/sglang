"""CPU regression coverage for V4.1 image identity and KV prefix matching.

Run directly with Python. Production methods are AST-loaded to avoid importing
the GPU runtime; tensors, msgspec items, preprocessing and RadixKey are real.
"""
import ast
import asyncio
import copy
import hashlib
import importlib.util
import json
import sys
import types
import unittest
from array import array
from collections import defaultdict
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Dict, List, Optional, Tuple
from unittest.mock import patch

import msgspec
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IDENTITY = load_module("dsv41_identity_under_test", "multimodal/dsv41/cache_identity.py")
IMAGES = load_module("dsv41_preprocess_under_test", "multimodal/deepseek_v41_image_processing.py")


def install(relative, names, env):
    source = ast.parse((ROOT / relative).read_text())
    nodes = [copy.deepcopy(n) for n in source.body if getattr(n, "name", None) in names]
    nodes.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(ROOT / relative), "exec"), env)


class Modality(Enum):
    IMAGE = 1
    AUDIO = 2
    VIDEO = 3


class MultimodalInputFormat(Enum):
    NORMAL = 1


ENV = dict(
    __name__=__name__, torch=torch, np=np, msgspec=msgspec, hashlib=hashlib,
    Optional=Optional, List=List, Dict=Dict, Tuple=Tuple,
    Modality=Modality, MultimodalInputFormat=MultimodalInputFormat,
    MultimodalDataValue=object, MM_PAD_SHIFT_VALUE=1_000_000,
    _MM_HASH_MASK=(1 << 64) - 1, array=array, defaultdict=defaultdict,
    parse_content_hash=None, CONTENT_HASH_PREFIX="sha256:", _SHA256_HEX_LENGTH=64,
)
ENV["flatten_nested_list"] = lambda xs: [
    y for x in xs for y in (ENV["flatten_nested_list"](x) if isinstance(x, list) else [x])
]
install("utils/common.py", {"assert_int64_array"}, ENV)
install("managers/mm_utils.py", {"tensor_hash", "hash_feature"}, ENV)
install("multimodal/cache/identity.py", {"parse_content_hash", "_hash_parts", "resolve_multimodal_item_hash"}, ENV)
install("managers/schedule_batch.py", {"_compute_pad_value", "MultimodalDataItem"}, ENV)
ENV["MultiModalityDataPaddingPattern"] = object
install("managers/mm_utils.py", {"MultiModalityDataPaddingPatternMultimodalTokens"}, ENV)
install("mem_cache/radix_cache.py", {"RadixKey"}, ENV)
ENV.update(
    asyncio=asyncio, GPU_PLAN_KEY=IMAGES.GPU_PLAN_KEY,
    image_token_types=IMAGES.image_token_types, prepare_image_gpu=IMAGES.prepare_image_gpu,
    MultimodalProcessorOutput=NS,
)
processor = ast.parse((ROOT / "multimodal/processors/deepseek_v41.py").read_text())
methods = [
    n for cls in processor.body if getattr(cls, "name", None) == "DeepseekV41ImageProcessor"
    for n in cls.body if getattr(n, "name", None) in ("process_mm_data_async", "_preprocess_image")
]
assert len(methods) == 2
exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), "<production processor>", "exec"), ENV)


def module_with(name, **values):
    module = types.ModuleType(name)
    module.__dict__.update(values)
    return module


MODULES = {
    name: module_with(name) for name in [
        "sglang", "sglang.srt", "sglang.srt.multimodal", "sglang.srt.multimodal.dsv41",
        "sglang.srt.managers",
    ]
}
MODULES.update({
    "sglang.srt.multimodal.cache": module_with(
        "sglang.srt.multimodal.cache", resolve_multimodal_item_hash=ENV["resolve_multimodal_item_hash"]
    ),
    "sglang.srt.multimodal.dsv41.cache_identity": IDENTITY,
    "sglang.srt.managers.mm_utils": module_with("sglang.srt.managers.mm_utils", hash_feature=ENV["hash_feature"]),
    "sglang.srt.environ": module_with(
        "sglang.srt.environ", envs=NS(SGLANG_MM_SKIP_COMPUTE_HASH=NS(get=lambda: False))
    ),
})


class ImageIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.args = NS(
            vision_patch_size=14, vision_downsample_ratio=3,
            vision_max_wh_ratio=None, vision_min_pixels=295936, vision_max_n_token=1024,
        )
        cls.pixels = [
            Image.new("RGB", (798, 560), (127, 127, 127)),
            Image.new("RGB", (532, 840), (127, 127, 127)),
        ]
        cls.prepared = [IMAGES.patchify_image(im, cls.args) for im in cls.pixels]

    def setUp(self):
        self.modules = patch.dict(sys.modules, MODULES)
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def item(self, which=0, *, grid=None, config=None, plan=None, start=0, feature=None, existing_hash=None):
        patches, h, w, lh, lw = self.prepared[which]
        metadata = dict(n_vit_h=h, n_vit_w=w)
        if grid is not None:
            metadata.update(n_vit_h=grid[0], n_vit_w=grid[1])
        if config is not None:
            metadata["dsv41_image_cache_config"] = config
        if plan is not None:
            metadata["dsv41_gpu_plan"] = plan
        return ENV["MultimodalDataItem"](
            modality=Modality.IMAGE, feature=patches if feature is None else feature,
            hash=existing_hash, offsets=[(start, start + IMAGES.num_image_tokens(lh, lw) - 1)],
            model_specific_data=metadata,
        )

    def test_equal_patch_bytes_and_token_counts_do_not_alias_grids(self):
        a, b = self.item(0), self.item(1)
        self.assertTrue(torch.equal(a.feature, b.feature))
        self.assertEqual(ENV["hash_feature"](a.feature), ENV["hash_feature"](b.feature))
        self.assertEqual(a.offsets, b.offsets)
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)
        self.assertNotEqual(a.pad_value, b.pad_value)

    def test_identical_image_reuses_identity_at_another_prompt_offset(self):
        a, b = self.item(start=0), self.item(start=512)
        a.set_pad_value()
        b.set_pad_value()
        self.assertEqual((a.hash, a.pad_value), (b.hash, b.pad_value))

    def test_legacy_raw_hash_is_not_reused(self):
        a = self.item()
        legacy = ENV["hash_feature"](a.feature)
        a.set_pad_value()
        self.assertNotEqual(a.hash, legacy)
        self.assertNotEqual(a.pad_value, ENV["_compute_pad_value"](legacy))

    def test_existing_content_hash_is_scoped_by_grid(self):
        a, b = self.item(0, existing_hash=123), self.item(1, existing_hash=123)
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)

    def test_different_pixels_same_grid_keep_different_identity(self):
        a, b = self.item(), self.item(feature=self.prepared[0][0] + 0.25)
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)

    def test_backend_is_part_of_identity(self):
        a = self.item(config=dict(backend="cpu", patch_size=14, downsample_ratio=3))
        b = self.item(config=dict(backend="gpu", patch_size=14, downsample_ratio=3))
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)

    def test_downsampling_is_part_of_identity(self):
        a = self.item(config=dict(backend="cpu", patch_size=14, downsample_ratio=3))
        b = self.item(config=dict(backend="cpu", patch_size=14, downsample_ratio=2))
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)

    def test_gpu_resize_padding_plan_is_part_of_identity(self):
        common = dict(height=560, width=798, resize_h=558, resize_w=798, left=0, patch_size=14)
        a = self.item(plan=dict(common, top=0))
        b = self.item(plan=dict(common, top=1))
        a.set_pad_value()
        b.set_pad_value()
        self.assertNotEqual(a.hash, b.hash)

    def test_metadata_dict_order_does_not_change_identity(self):
        a = self.item(plan=dict(height=560, width=798, top=1))
        b = self.item(plan=dict(top=1, width=798, height=560))
        a.set_pad_value()
        b.set_pad_value()
        self.assertEqual(a.hash, b.hash)

    def test_unrelated_image_hash_remains_unchanged(self):
        a = ENV["MultimodalDataItem"](modality=Modality.IMAGE, feature=self.prepared[0][0])
        a.set_pad_value()
        self.assertEqual(a.hash, ENV["hash_feature"](a.feature))

    def test_non_image_metadata_does_not_activate_vision_hashing(self):
        a = ENV["MultimodalDataItem"](
            modality=Modality.AUDIO, feature=torch.arange(20),
            model_specific_data=dict(n_vit_h=40, n_vit_w=57),
        )
        a.set_pad_value()
        self.assertEqual(a.hash, ENV["hash_feature"](a.feature))

    def test_precomputed_embedding_is_scoped_by_grid(self):
        values = torch.arange(282 * 4).reshape(282, 4)
        items = []
        for h, w in [(40, 57), (60, 38)]:
            a = ENV["MultimodalDataItem"](
                modality=Modality.IMAGE, precomputed_embeddings=values,
                offsets=[(0, 281)], model_specific_data=dict(n_vit_h=h, n_vit_w=w),
            )
            a.set_pad_value()
            items.append(a)
        self.assertNotEqual(items[0].hash, items[1].hash)

    def test_repeated_preparation_preserves_hash_and_pad_value(self):
        a = self.item()
        a.set_pad_value()
        first = a.hash, a.pad_value
        a.set_pad_value()
        self.assertEqual(first, (a.hash, a.pad_value))
        clone = ENV["MultimodalDataItem"](
            modality=a.modality, feature=a.feature, hash=a.hash, pad_value=a.pad_value,
            offsets=a.offsets, model_specific_data=dict(a.model_specific_data),
        )
        clone.set_pad_value()
        self.assertEqual(first, (clone.hash, clone.pad_value))

    def test_malformed_grid_fails_before_caching(self):
        for metadata in [
            dict(n_vit_h=40), dict(n_vit_w=57), dict(n_vit_h=0, n_vit_w=57),
            dict(n_vit_h=-1, n_vit_w=57), dict(n_vit_h=True, n_vit_w=57),
            dict(n_vit_h="40", n_vit_w=57),
        ]:
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                IDENTITY.image_cache_namespace(metadata)

    def test_actual_radix_page_match_cannot_reuse_another_grid(self):
        # A complete 256-token text page may be reused; image pages must differ.
        padder = ENV["MultiModalityDataPaddingPatternMultimodalTokens"]()
        prefix = [11] * 256
        ids = prefix + [7] * 282 + [12] * 32
        old_pad = ENV["_compute_pad_value"](ENV["hash_feature"](self.prepared[0][0]))
        legacy_ids = prefix + [old_pad] * 282 + [12] * 32
        legacy = ENV["RadixKey"](array("q", legacy_ids))
        self.assertGreater(legacy.match(legacy, page_size=256), len(prefix))
        keys = []
        for which in [0, 1, 0]:
            item = self.item(which, start=256)
            item.set_pad_value()
            mm = NS(mm_items=[item], im_token_id=7, audio_token_id=None, video_token_id=None)
            original = array("q", ids)
            padded = padder.pad_input_tokens(original, mm)
            self.assertEqual(original, array("q", ids))
            keys.append(ENV["RadixKey"](padded))
        self.assertEqual(keys[0].match(keys[1], page_size=256), len(prefix))
        self.assertGreater(keys[0].match(keys[2], page_size=256), len(prefix))

    def processor(self, backend):
        async def load(*args, **kwargs):
            return NS(images=self.pixels)
        ns = NS(
            image_token_id=7, hf_config=self.args, preprocess_backend=backend, mm_tokens=NS(),
            load_mm_data=load, cpu_patchify=IMAGES.patchify_image,
            keep_mm_features_on_device=False, _prepare_mm_items_for_transport=lambda xs: xs,
            mm_preprocess_cache=NS(enabled=False),  # the uncached path under test
        )
        ns._preprocess_image = lambda image: ENV["_preprocess_image"](ns, image)
        return ns

    def test_real_cpu_processor_emits_complete_identity_metadata(self):
        result = asyncio.run(ENV["process_mm_data_async"](
            self.processor("cpu"), self.pixels, [11, 7, 12, 7, 13], None
        ))
        self.assertEqual(len(result.mm_items), 2)
        for item in result.mm_items:
            self.assertEqual(item.dsv41_image_cache_config, dict(backend="cpu", patch_size=14, downsample_ratio=3))
            item.set_pad_value()
        self.assertNotEqual(result.mm_items[0].hash, result.mm_items[1].hash)

    def test_real_gpu_preparation_emits_plan_and_distinct_identity(self):
        result = asyncio.run(ENV["process_mm_data_async"](
            self.processor("gpu"), self.pixels, [11, 7, 12, 7, 13], None
        ))
        for item in result.mm_items:
            self.assertIn("dsv41_gpu_plan", item.model_specific_data)
            self.assertEqual(item.dsv41_image_cache_config["backend"], "gpu")
            item.set_pad_value()
        self.assertNotEqual(result.mm_items[0].hash, result.mm_items[1].hash)


if __name__ == "__main__":
    unittest.main(verbosity=2)
