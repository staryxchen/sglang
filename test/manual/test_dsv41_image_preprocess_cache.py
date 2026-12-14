"""CPU regression coverage for the V4.1 multimodal preprocess cache.

Run directly with Python. The cache coordinator (MediaArtifactCacheMixin), the
V4.1 processor methods and MultimodalDataItem are AST-loaded from the production
files so the GPU runtime is not imported; the preprocess cache, media identity
and V4.1 image preprocessing are the real modules.
"""

import ast
import asyncio
import concurrent.futures
import copy
import hashlib
import importlib.util
import io
import sys
import threading
import types
import unittest
from array import array
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable

import msgspec
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"
sys.path.insert(0, str(ROOT.parents[1]))

from sglang.srt.multimodal import cache as mm_cache  # noqa: E402  (CPU-only module)
from sglang.srt.multimodal.dsv41.cache_identity import (  # noqa: E402
    image_cache_namespace,
)


def load_module(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IMAGES = load_module(
    "dsv41_preprocess_under_test", "multimodal/deepseek_v41_image_processing.py"
)


def install(relative, names, env):
    source = ast.parse((ROOT / relative).read_text())
    nodes = [copy.deepcopy(n) for n in source.body if getattr(n, "name", None) in names]
    missing = set(names) - {n.name for n in nodes}
    assert not missing, f"{relative}: {missing}"
    nodes.insert(
        0,
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(ROOT / relative),
            "exec",
        ),
        env,
    )


def install_methods(relative, class_name, methods, env):
    """Exec selected methods of one class into a plain namespace dict."""
    source = ast.parse((ROOT / relative).read_text())
    cls = next(
        n for n in source.body if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    body = [copy.deepcopy(n) for n in cls.body if getattr(n, "name", None) in methods]
    missing = set(methods) - {n.name for n in body}
    assert not missing, f"{class_name}: {missing}"
    holder = ast.ClassDef(
        name="_Holder", bases=[], keywords=[], body=body, decorator_list=[]
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            holder,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / relative), "exec"), env)
    return {name: env["_Holder"].__dict__[name] for name in methods}


class Modality(Enum):
    IMAGE = 1
    AUDIO = 2
    VIDEO = 3


class MultimodalInputFormat(Enum):
    NORMAL = 1


ENV = dict(
    __name__=__name__,
    torch=torch,
    np=np,
    msgspec=msgspec,
    hashlib=hashlib,
    asyncio=asyncio,
    Optional=Optional,
    List=List,
    Dict=Dict,
    Tuple=Tuple,
    Any=Any,
    Mapping=Mapping,
    Sequence=Sequence,
    Protocol=Protocol,
    runtime_checkable=runtime_checkable,
    dataclass=dataclass,
    replace=replace,
    Image=Image,
    Modality=Modality,
    MultimodalInputFormat=MultimodalInputFormat,
    MultimodalDataValue=object,
    MM_PAD_SHIFT_VALUE=1_000_000,
    _MM_HASH_MASK=(1 << 64) - 1,
    array=array,
    defaultdict=defaultdict,
    CacheLookup=mm_cache.CacheLookup,
    CacheMiss=mm_cache.CacheMiss,
    MediaSnapshot=mm_cache.MediaSnapshot,
    build_artifact_key=mm_cache.build_artifact_key,
    media_preprocess_kwargs=mm_cache.media_preprocess_kwargs,
    parse_content_hash=mm_cache.parse_content_hash,
    snapshot_media=mm_cache.snapshot_media,
    resolve_multimodal_item_hash=mm_cache.resolve_multimodal_item_hash,
    image_cache_namespace=image_cache_namespace,
)
ENV["flatten_nested_list"] = lambda xs: [
    y
    for x in xs
    for y in (ENV["flatten_nested_list"](x) if isinstance(x, list) else [x])
]
ENV["load_image"] = lambda data, gpu: (
    Image.open(io.BytesIO(data if isinstance(data, bytes) else data.encode())),
    None,
)
install("managers/mm_utils.py", {"tensor_hash", "hash_feature"}, ENV)
# resolve_multimodal_item_hash imports hash_feature lazily from the GPU-dependent mm_utils module.
for _name, _values in (
    ("sglang.srt.managers", {}),
    ("sglang.srt.managers.mm_utils", {"hash_feature": ENV["hash_feature"]}),
):
    if _name not in sys.modules:
        sys.modules[_name] = types.ModuleType(_name)
    sys.modules[_name].__dict__.update(_values)
install("managers/schedule_batch.py", {"_compute_pad_value", "MultimodalDataItem"}, ENV)
install(
    "multimodal/media_artifacts/base.py",
    {"MediaArtifact", "MediaArtifactInput", "MediaArtifactCacheMixin"},
    ENV,
)
ENV.update(
    GPU_PLAN_KEY=IMAGES.GPU_PLAN_KEY,
    image_token_types=IMAGES.image_token_types,
    prepare_image_gpu=IMAGES.prepare_image_gpu,
    MultimodalProcessorOutput=NS,
)
install("multimodal/processors/deepseek_v41.py", {"DeepseekV41ImageArtifact"}, ENV)
METHODS = install_methods(
    "multimodal/processors/deepseek_v41.py",
    "DeepseekV41ImageProcessor",
    [
        "_preprocess_image",
        "prepare_artifact_batch",
        "_run_preprocess_and_build_artifact_batch",
        "compose_image_artifacts",
        "process_mm_data_async",
    ],
    ENV,
)
ARGS = NS(
    vision_patch_size=14,
    vision_downsample_ratio=3,
    vision_max_n_token=1024,
    vision_min_pixels=295936,
    vision_max_wh_ratio=None,
    image_token_id=129264,
)
IMAGE_TOKEN = ARGS.image_token_id


class Processor(ENV["MediaArtifactCacheMixin"]):
    """The V4.1 processor's methods on the real mixin, with base-processor state stubbed."""

    artifact_modality = Modality.IMAGE
    artifact_option_defaults = {"detail": "auto"}
    gpu_image_decode = False
    keep_mm_features_on_device = False

    def __init__(self, cache_mb=64, backend="cpu"):
        self.hf_config = ARGS
        self.image_token_id = IMAGE_TOKEN
        self.server_args = NS(base_gpu_id=0)
        self.preprocess_backend = backend
        self.cpu_patchify = IMAGES.patchify_image
        self.mm_preprocess_cache = mm_cache.MultimodalPreprocessCache(
            max_size_bytes=cache_mb * 1024 * 1024, max_entries=8192
        )
        self.trust_mm_content_hashes = False
        self.processor_fingerprint = "sha256:" + "ab" * 32
        self.io_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        self.mm_processor_executor = None
        self.prepared = []  # (media size, thread id) of every preprocessed miss
        self.uncached_calls = 0
        self.mm_tokens = None

    def _is_preprocessed_input(self, item):
        return isinstance(item, dict) and item.get("format") == "processor_output"

    def _prepare_mm_items_for_transport(self, items):
        return items

    async def load_mm_data(self, input_text, image_data=None, multimodal_tokens=None):
        self.uncached_calls += 1
        return NS(images=[Image.open(io.BytesIO(b)) for b in image_data])

    async def _run_preprocess_and_build_artifact_batch(self, entries):
        return await METHODS["_run_preprocess_and_build_artifact_batch"](self, entries)

    def prepare_artifact_batch(self, entries, **kw):
        self.prepared.extend(
            (entry.media.size, threading.get_ident()) for entry in entries
        )
        return METHODS["prepare_artifact_batch"](self, entries, **kw)


for _name in ("_preprocess_image", "compose_image_artifacts", "process_mm_data_async"):
    setattr(Processor, _name, METHODS[_name])


def png(width, height, seed):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(
        buf, "PNG"
    )
    return buf.getvalue()


def prompt(n_images):
    return [1, 2] + sum(([IMAGE_TOKEN, 3] for _ in range(n_images)), []) + [4]


def run(coro):
    return asyncio.run(coro)


class PreprocessCacheTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = png(640, 480, 1), png(800, 600, 2)

    def test_repeated_image_is_preprocessed_once(self):
        p = Processor()
        first = run(p.process_mm_data_async([self.a, self.b], prompt(2), NS()))
        second = run(p.process_mm_data_async([self.a], prompt(1), NS()))
        self.assertEqual(len(p.prepared), 2)  # a and b once each
        self.assertEqual(first.mm_items[0].hash, second.mm_items[0].hash)
        self.assertEqual(first.mm_items[0].pad_value, second.mm_items[0].pad_value)
        self.assertTrue(
            torch.equal(first.mm_items[0].feature, second.mm_items[0].feature)
        )
        self.assertEqual(p.uncached_calls, 0)

    def test_duplicate_in_one_request_shares_work(self):
        p = Processor()
        out = run(p.process_mm_data_async([self.a, self.a], prompt(2), NS()))
        self.assertEqual(len(p.prepared), 1)
        self.assertEqual(out.mm_items[0].hash, out.mm_items[1].hash)
        self.assertNotEqual(out.mm_items[0].offsets, out.mm_items[1].offsets)

    def test_cached_output_matches_uncached_path(self):
        cached = run(
            Processor().process_mm_data_async([self.a, self.b], prompt(2), NS())
        )
        p0 = Processor(cache_mb=0)
        uncached = run(p0.process_mm_data_async([self.a, self.b], prompt(2), NS()))
        self.assertEqual(p0.uncached_calls, 1)
        self.assertEqual(cached.input_ids, uncached.input_ids)
        for c, u in zip(cached.mm_items, uncached.mm_items):
            self.assertEqual(c.offsets, u.offsets)
            self.assertTrue(torch.equal(c.feature, u.feature))
            self.assertEqual(c.model_specific_data, u.model_specific_data)
            # same identity as the uncached path: cache on/off never changes KV or embedding keys
            self.assertIsNone(u.hash)
            u.set_pad_value()
            self.assertEqual(c.hash, u.hash)
            self.assertEqual(c.pad_value, u.pad_value)

    def test_identity_follows_bytes_not_position(self):
        p = Processor()
        x = run(p.process_mm_data_async([self.a, self.b], prompt(2), NS()))
        y = run(p.process_mm_data_async([self.b, self.a], prompt(2), NS()))
        self.assertEqual(x.mm_items[0].hash, y.mm_items[1].hash)
        self.assertNotEqual(x.mm_items[0].hash, x.mm_items[1].hash)

    def test_same_pixels_other_geometry_never_alias(self):
        tall = png(480, 640, 1)  # different bytes and grid
        p = Processor()
        x = run(p.process_mm_data_async([self.a, tall], prompt(2), NS()))
        self.assertNotEqual(x.mm_items[0].hash, x.mm_items[1].hash)
        self.assertNotEqual(
            x.mm_items[0].model_specific_data["n_vit_h"],
            x.mm_items[1].model_specific_data["n_vit_h"],
        )

    def test_item_metadata_is_a_copy(self):
        p = Processor()
        x = run(p.process_mm_data_async([self.a], prompt(1), NS()))
        x.mm_items[0].model_specific_data["dsv41_image_cache_config"]["backend"] = (
            "mutated"
        )
        y = run(p.process_mm_data_async([self.a], prompt(1), NS()))
        self.assertEqual(
            y.mm_items[0].model_specific_data["dsv41_image_cache_config"]["backend"],
            "cpu",
        )

    def test_placeholder_mismatch_raises(self):
        with self.assertRaises(ValueError):
            run(Processor().process_mm_data_async([self.a, self.b], prompt(1), NS()))

    def test_preprocessed_input_uses_uncached_path(self):
        p = Processor()
        item = {"format": "processor_output"}
        with self.assertRaises(Exception):
            run(p.process_mm_data_async([item], prompt(1), NS()))
        self.assertEqual(p.uncached_calls, 1)
        self.assertEqual(p.prepared, [])

    def test_misses_run_off_the_event_loop_thread(self):
        p = Processor()
        main = threading.get_ident()
        run(p.process_mm_data_async([self.a], prompt(1), NS()))
        self.assertNotEqual(p.prepared[0][1], main)

    def test_gpu_backend_caches_pixels_and_plan(self):
        p = Processor(backend="gpu")
        x = run(p.process_mm_data_async([self.a], prompt(1), NS()))
        run(p.process_mm_data_async([self.a], prompt(1), NS()))
        self.assertEqual(len(p.prepared), 1)
        self.assertIn(IMAGES.GPU_PLAN_KEY, x.mm_items[0].model_specific_data)

    def test_cache_value_never_keeps_a_cuda_feature(self):
        artifact = ENV["DeepseekV41ImageArtifact"](
            content_digest="sha256:" + "0" * 64,
            artifact_key="k",
            feature_hash=1,
            feature=NS(device=NS(type="cuda")),
            model_specific_data={},
            n_llm_h=1,
            n_llm_w=1,
        )
        self.assertIsNone(artifact.cache_value().feature)
        self.assertFalse(artifact.cache_value().has_feature)


if __name__ == "__main__":
    unittest.main()
