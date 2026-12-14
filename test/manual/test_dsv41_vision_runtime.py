"""CPU integration for the real ViT, planner, LRU and global image scatter.

Device collectives are simulated with deterministic rank buffers. GPU/HIP
kernels are covered separately by service tests, not by this file.
"""

import abc
import ast
import importlib.util
import logging
import sys
import threading
import unittest
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS
from typing import List, Optional
from unittest.mock import patch

import torch
from test_dsv41_vit_batch import load_vit

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def install(env, path, names):
    source = ast.parse((ROOT / path).read_text())
    nodes = [n for n in source.body if getattr(n, "name", None) in names]
    nodes.insert(
        0,
        ast.ImportFrom(
            module="__future__", names=[ast.alias(name="annotations")], level=0
        ),
    )
    exec(
        compile(
            ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
            str(ROOT / path),
            "exec",
        ),
        env,
    )


QUEUE = module("vision_runtime_queue_test", "models/deepseek_v41_vision_queue.py")
PLAN = module("vision_runtime_plan_test", "models/deepseek_v41_vision_plan.py")
LIMIT = module("vision_runtime_limit_test", "arg_groups/dsv41_vision.py")
ENV = dict(
    __name__=__name__,
    abc=abc,
    OrderedDict=OrderedDict,
    dataclass=lambda **kw: dataclass(**{k: v for k, v in kw.items() if k != "kw_only"}),
    replace=replace,
    torch=torch,
    List=List,
    Optional=Optional,
    BaseTokenToKVPoolAllocator=object,
    logging=logging,
    logger=logging.getLogger(__name__),
    ImageQueue=QUEUE.ImageQueue,
    resolve_dsv41_vision_limits=LIMIT.resolve_dsv41_vision_limits,
    plan_required=PLAN.plan_required,
    append_prefetch=PLAN.append_prefetch,
    underfilled_ranks=PLAN.underfilled_ranks,
    GPU_PLAN_KEY="dsv41_gpu_plan",
    IMAGE_START=0,
    IMAGE=1,
    IMAGE_NEW_LINE=2,
    IMAGE_END=3,
)
install(
    ENV,
    "mem_cache/multimodal_cache.py",
    {"MultimodalCache", "EmbeddingResult", "MultiModalStaticCache", "_get_tensor_size"},
)
install(ENV, "multimodal/deepseek_v41_image_processing.py", {"image_token_types"})
install(
    ENV,
    "models/deepseek_v41_vision_runtime.py",
    {"gather_image_spans", "V41VisionRuntime"},
)


@dataclass
class MM:
    mm_items: list


class Group:
    rank_in_group = 0
    world_size = 1

    def __init__(self):
        self.calls = 0

    def all_gather(self, packed, dim):
        self.calls += 1
        return packed


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vit = load_vit()
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(13)
        config = NS(
            vision_patch_size=2,
            vision_dim=16,
            vision_n_heads=2,
            vision_inter_dim=24,
            vision_n_layers=2,
            vision_rope_theta=10000.0,
            vision_downsample_ratio=3,
            vision_max_n_token=8,
            hidden_size=20,
            dim=20,
        )
        self.model = NS(
            config=config,
            vision=self.vit["ViT"](config).eval(),
            aligner=self.vit["Aligner"](config).eval(),
            image_start=torch.randn(20),
            image_newline=torch.randn(20),
            image_end=torch.randn(20),
            tp_size=1,
        )
        self.text = torch.nn.Embedding(100, 20)
        self.model.get_input_embeddings = lambda: self.text
        self.group = Group()
        self.runtime = ENV["V41VisionRuntime"](
            self.model,
            self.group,
            NS(
                dsv41_vision_batch_max_patches=45,
                dsv41_vision_target_patches_per_rank=0,
            ),
        )
        self.cache = ENV["MultiModalStaticCache"](1000000)
        self.mm_module = NS(embedding_cache=self.cache)
        self.stub = patch.dict(
            sys.modules, {"sglang.srt.managers": NS(mm_schedule=self.mm_module)}
        )
        self.stub.start()
        self.addCleanup(self.stub.stop)
        self.encoded = []
        self.model.vision.patch_embed.register_forward_pre_hook(
            lambda _, args: self.encoded.append(args[0].shape[0])
        )

    def image(self, key, start, shape=(3, 3), feature=None):
        h, w = shape
        count = 2 + ((h + 2) // 3) * (((w + 2) // 3) + 1)
        return NS(
            hash=key,
            n_vit_h=h,
            n_vit_w=w,
            offsets=[(start, start + count - 1)],
            modality=NS(name="IMAGE"),
            feature=torch.randn(h * w, 3, 2, 2) if feature is None else feature,
            model_specific_data={},
            precomputed_embeddings=None,
            reconstruct=lambda *a, **kw: None,
        )

    def batch(self, mm, start, length):
        ids = torch.full((length,), 11, dtype=torch.long)
        for item in mm.mm_items:
            lo, end = item.offsets[0]
            lo, hi = max(lo, start), min(end + 1, start + length)
            if hi > lo:
                ids[lo - start : hi - start] = 1000 + item.hash
        return NS(
            rids=["request"],
            mm_inputs=[mm],
            extend_prefix_lens_cpu=[start],
            extend_seq_lens_cpu=[length],
            input_ids=ids,
        )

    def reference(self, item):
        h, w = item.n_vit_h, item.n_vit_w
        features = self.model.aligner(self.model.vision(item.feature, h, w), h, w)
        types = ENV["image_token_types"]((h + 2) // 3, (w + 2) // 3)
        span = torch.empty(len(types), 20)
        for kind, value in enumerate(
            (
                self.model.image_start,
                features,
                self.model.image_newline,
                self.model.image_end,
            )
        ):
            span[types == kind] = value
        return span

    @torch.inference_mode()
    def test_packed_encoder_matches_original_complete_spans(self):
        items = [self.image(1, 0), self.image(2, 4, (2, 4))]
        occurrences = self.runtime.queue.prepare(self.batch(MM(items), 0, 9)).required
        expected = [self.reference(item) for item in items]
        self.encoded.clear()
        actual = self.runtime._encode_batch(occurrences)
        self.assertEqual(self.encoded, [17])
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, atol=2e-6, rtol=2e-5)

    @torch.inference_mode()
    def test_lru_eviction_does_not_lose_current_rows_and_reencodes_later(self):
        a, b = self.image(1, 0), self.image(2, 4)
        again = self.image(1, 8, feature=a.feature)
        mm = MM([a, b, again])
        self.cache.max_size = 4 * 20 * 4  # One full span.
        expected_a, expected_b = self.reference(a), self.reference(b)
        self.encoded.clear()
        first = self.batch(mm, 0, 6)
        original = first.input_ids.clone()
        output = self.runtime.prepare_embeddings(first.input_ids, first)
        torch.testing.assert_close(
            output, torch.cat([expected_a, expected_b[:2]]), atol=2e-6, rtol=2e-5
        )
        torch.testing.assert_close(first.input_ids, original)
        second = self.batch(mm, 6, 2)
        torch.testing.assert_close(
            self.runtime.prepare_embeddings(second.input_ids, second),
            expected_b[2:],
            atol=2e-6,
            rtol=2e-5,
        )
        self.assertEqual(self.encoded, [18])
        third = self.batch(mm, 8, 4)
        torch.testing.assert_close(
            self.runtime.prepare_embeddings(third.input_ids, third),
            expected_a,
            atol=2e-6,
            rtol=2e-5,
        )
        self.assertEqual(self.encoded, [18, 9])

    @torch.inference_mode()
    def test_prefetch_stops_at_target_and_consumes_lru_without_encoding(self):
        self.runtime.target = 18
        mm = MM([self.image(1, 4), self.image(2, 8)])
        first = self.batch(mm, 0, 4)
        output = self.runtime.prepare_embeddings(first.input_ids, first)
        torch.testing.assert_close(output, self.text(first.input_ids))
        self.assertEqual(self.encoded, [18])
        self.assertEqual(len(self.cache), 2)
        second = self.batch(mm, 4, 8)
        self.runtime.prepare_embeddings(second.input_ids, second)
        self.assertEqual(self.encoded, [18])
        self.assertEqual(self.group.calls, 1)

    @torch.inference_mode()
    def test_prefetch_skips_nonfitting_image_and_retries_it_next_chunk(self):
        self.runtime.target = 40
        items = [
            self.image(1, 0, (6, 6)),  # 36 required patches; 9 fit in cap 45.
            self.image(2, 8, (3, 6)),  # 18: cannot fit the first tail.
            self.image(2, 13, (3, 6)),
            self.image(3, 18, (3, 3)),  # 9: fits, despite the earlier rejection.
        ]
        items[2].feature = items[1].feature
        mm = MM(items)
        first = self.batch(mm, 0, 8)
        self.runtime.prepare_embeddings(first.input_ids, first)
        self.assertEqual(self.encoded, [45])
        self.assertEqual({key[1] for key in self.cache.mm_cache}, {1, 3})
        second = self.batch(mm, 8, 5)
        result = self.runtime.prepare_embeddings(second.input_ids, second)
        torch.testing.assert_close(
            result, self.reference(items[1]), atol=2e-6, rtol=2e-5
        )
        self.assertEqual(self.encoded[:2], [45, 18])

    @torch.inference_mode()
    def test_required_images_split_at_cap_and_gather_once(self):
        items = [self.image(i, 4 * i) for i in range(7)]
        mm = MM(items)
        expected = torch.cat([self.reference(item) for item in items])
        self.encoded.clear()
        self.cache.max_size = 1  # All rows must survive insertion rejection.
        current = self.batch(mm, 0, 28)
        output = self.runtime.prepare_embeddings(current.input_ids, current)
        torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
        self.assertEqual(self.encoded, [45, 18])
        self.assertEqual(self.group.calls, 1)
        self.assertEqual(len(self.cache), 0)

    def test_invalid_span_fails_before_collective(self):
        item = self.image(1, 0)
        item.offsets = [(0, 4)]
        current = self.batch(MM([item]), 0, 5)
        with self.assertRaisesRegex(ValueError, "offsets"):
            self.runtime.prepare_embeddings(current.input_ids, current)
        self.assertEqual(self.group.calls, 0)
        self.assertEqual(self.encoded, [])

    def test_four_rank_gather_order_padding_empty_rank_and_owned_storage(self):
        items = [
            NS(shape=(1, n), start=0, end=n + 2, key=i) for i, n in enumerate([2, 3, 5])
        ]
        work = PLAN.plan_required(items, 4, 20, 0)
        spans = [torch.full((occ.end, 2), float(i + 1)) for i, occ in enumerate(items)]
        sizes = [
            sum(items[i].end for i, o in enumerate(work.owners) if o == r)
            for r in range(4)
        ]
        width = max(sizes)
        packed = []
        for r in range(4):
            buffer = torch.zeros(width, 2)
            cursor = 0
            for i, o in enumerate(work.owners):
                if o == r:
                    buffer[cursor : cursor + len(spans[i])] = spans[i]
                    cursor += len(spans[i])
            packed.append(buffer)
        for rank in range(4):
            all_rows = torch.cat(packed)

            def gather(value, dim):
                torch.testing.assert_close(value, packed[rank])
                return all_rows

            group = NS(world_size=4, rank_in_group=rank, all_gather=gather)
            local = {i: spans[i] for i, o in enumerate(work.owners) if o == rank}
            actual = ENV["gather_image_spans"](
                local, work, group, 2, "cpu", torch.float32
            )
            all_rows.zero_()
            for a, b in zip(actual, spans):
                torch.testing.assert_close(a, b)
                self.assertEqual(
                    a.untyped_storage().nbytes(), a.numel() * a.element_size()
                )

    @torch.inference_mode()
    def test_four_rank_runtime_keeps_lru_and_collective_plans_consistent(self):
        barrier = threading.Barrier(4, timeout=10)
        buffers = [None] * 4
        local = threading.local()
        caches = [ENV["MultiModalStaticCache"](4 * 20 * 4) for _ in range(4)]

        class RankCache:
            @property
            def embedding_cache(self):
                return caches[local.rank]

        class RankGroup:
            world_size = 4

            def __init__(self, rank):
                self.rank_in_group = rank

            def all_gather_object(self, obj):
                buffers[self.rank_in_group] = obj
                barrier.wait()
                result = list(buffers)
                barrier.wait()
                return result

            def all_gather(self, tensor, dim):
                buffers[self.rank_in_group] = tensor
                barrier.wait()
                if len({tuple(value.shape) for value in buffers}) != 1:
                    raise AssertionError(
                        "Rank plans produced different collective sizes"
                    )
                result = torch.cat(buffers)
                barrier.wait()
                return result

        runtimes = [
            ENV["V41VisionRuntime"](
                self.model,
                RankGroup(rank),
                NS(
                    dsv41_vision_batch_max_patches=45,
                    dsv41_vision_target_patches_per_rank=18,
                ),
            )
            for rank in range(4)
        ]
        items = [self.image(i, i * 4) for i in range(6)]
        mm = MM(items)
        expected = torch.cat([self.reference(item) for item in items])

        def run_rank(rank, start, length):
            local.rank = rank
            with torch.inference_mode():
                current = self.batch(mm, start, length)
                return runtimes[rank].prepare_embeddings(current.input_ids, current)

        with patch.dict(
            sys.modules, {"sglang.srt.managers": NS(mm_schedule=RankCache())}
        ):
            with ThreadPoolExecutor(max_workers=4) as executor:
                for start, length in ((0, 12), (12, 12), (0, 4)):
                    futures = [
                        executor.submit(run_rank, rank, start, length)
                        for rank in range(4)
                    ]
                    for future in futures:
                        torch.testing.assert_close(
                            future.result(),
                            expected[start : start + length],
                            atol=2e-6,
                            rtol=2e-5,
                        )
                    states = [
                        (tuple(cache.mm_cache), cache.current_size) for cache in caches
                    ]
                    self.assertTrue(all(state == states[0] for state in states))

    @torch.inference_mode()
    def test_rank_cache_divergence_recovers_without_wrong_spans_or_hang(self):
        items = [self.image(i + 1, i * 4) for i in range(3)]
        mm = MM(items)
        spans = [self.reference(item) for item in items]
        expected = torch.cat(spans)
        occurrences = self.runtime.queue.prepare(self.batch(mm, 0, 12)).required
        cases = {
            "all_hits": [{0, 1, 2}] * 4,
            "one_rank_all_hits": [{0, 1, 2}, set(), set(), set()],
            "different_widths": [{0}, set(), {1}, set()],
            "same_width_different_images": [{0}, {1}, {0}, {1}],
            "different_capacities": [set()] * 4,
            "prefetch_cache_divergence": [{0, 1}, {0}, {0, 1}, {0}],
            "layout_mismatch": [set()] * 4,
        }
        for name, keep in cases.items():
            with self.subTest(name=name):
                local = threading.local()
                barrier = threading.Barrier(4, timeout=10)
                buffers = [None] * 4
                data_calls = [0] * 4
                caches = [
                    ENV["MultiModalStaticCache"](
                        (i + 1) * 320 if name == "different_capacities" else 1000000
                    )
                    for i in range(4)
                ]
                for rank in range(4):
                    for i in keep[rank]:
                        caches[rank].set(
                            occurrences[i].key,
                            ENV["EmbeddingResult"](embedding=spans[i].clone()),
                        )

                class RankCache:
                    @property
                    def embedding_cache(self):
                        return caches[local.rank]

                class RankGroup:
                    world_size = 4

                    def __init__(self, rank):
                        self.rank_in_group = rank

                    def all_gather_object(self, obj):
                        buffers[self.rank_in_group] = obj
                        barrier.wait()
                        result = list(buffers)
                        barrier.wait()
                        return result

                    def all_gather(self, tensor, dim):
                        data_calls[self.rank_in_group] += 1
                        buffers[self.rank_in_group] = tensor
                        barrier.wait()
                        assert len({tuple(t.shape) for t in buffers}) == 1
                        result = torch.cat(buffers, dim=dim)
                        barrier.wait()
                        return result

                runtimes = [
                    ENV["V41VisionRuntime"](
                        self.model,
                        RankGroup(rank),
                        NS(
                            dsv41_vision_batch_max_patches=45,
                            dsv41_vision_target_patches_per_rank=(
                                18 if name == "prefetch_cache_divergence" else 0
                            ),
                        ),
                    )
                    for rank in range(4)
                ]

                def run(rank, length):
                    local.rank = rank
                    with torch.inference_mode():
                        current = self.batch(
                            mm,
                            0,
                            8 if name == "layout_mismatch" and rank == 1 else length,
                        )
                        return runtimes[rank].prepare_embeddings(
                            current.input_ids, current
                        )

                with patch.dict(
                    sys.modules,
                    {"sglang.srt.managers": NS(mm_schedule=RankCache())},
                ):
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        # The second step exercises eviction with unequal capacities.
                        lengths = (
                            (4, 12) if name == "prefetch_cache_divergence" else (12, 12)
                        )
                        for length in lengths:
                            futures = [
                                executor.submit(run, rank, length) for rank in range(4)
                            ]
                            for future in futures:
                                if name == "layout_mismatch":
                                    with self.assertRaisesRegex(ValueError, "image layout"):
                                        future.result()
                                else:
                                    torch.testing.assert_close(
                                        future.result(),
                                        expected[:length],
                                        atol=2e-6,
                                        rtol=2e-5,
                                    )
                self.assertEqual(len(set(data_calls)), 1)
                if name in ("all_hits", "layout_mismatch"):
                    self.assertEqual(data_calls, [0] * 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
