"""CPU behavior contracts for the V4.1 CP8 preparation boundary.

Run: python3 test/manual/test_dsv41_multimodal_cp.py
AST loading executes complete production methods without GPU module imports.
These tests do not validate CUDA kernels, NCCL, or distributed vision execution.
"""

import ast
import copy
import unittest
from contextlib import contextmanager
from functools import partial
from enum import Enum
from pathlib import Path
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[2] / "python/sglang/srt"
MODEL = "models/deepseek_v4.py"
CP_MM = "model_executor/runner/dsv41_cp_multimodal.py"

def node(path, name):
    body = ast.parse((ROOT / path).read_text()).body
    for part in name.split("."):
        found = next(n for n in body if getattr(n, "name", None) == part)
        body = found.body
    return copy.deepcopy(found)


def install(env, path, names):
    nodes = [node(path, name) for name in names]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + nodes,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), env)


class Modality(Enum):
    IMAGE = 1

    @classmethod
    def all(cls):
        return list(cls)


class Item(NS):
    def is_modality(self, modality):
        return modality == Modality.IMAGE

    def can_defer_cuda_ipc_feature_reconstruction(self):
        return False  # The fixture supplies ordinary CPU tensors.


def image(key, start, count):
    return Item(
        hash=key,
        pad_value=1000 + key,
        offsets=[(start, start + count - 1)],
        feature=torch.arange(count * 3).view(count, 3).float() + key * 100,
    )


class Mode:
    def is_context_parallel_extend(self):
        return True

    def is_extend(self):
        return True

    def is_extend_without_speculative(self):
        return True

    def is_decode(self):
        return False

    def is_decode_or_idle(self):
        return False

    def is_target_verify(self):
        return False


class Harness:
    def __init__(self, rank=0):
        self.cache, self.encodes, self.text_ids, self.calls = {}, [], [], []
        self.parallel = NS(
            attn_cp_rank=rank,
            attn_cp_size=8,
            tp_size=8,
            tp_group=NS(world_size=8),
            attn_tp_size=1,
            attn_dp_size=1,
            moe_ep_size=8,
            cp_strategy="interleave",
            pp_group=NS(world_size=1),
        )
        self.env = env = dict(
            torch=torch,
            nn=torch.nn,
            contextmanager=contextmanager,
            SimpleNamespace=NS,
            Modality=Modality,
            MultimodalInputs=NS,
            MM_PAD_SHIFT_VALUE=1000,
            PerImageRequestInfo=NS,
            EmbeddingResult=NS,
            _is_hip=False,
            _is_npu=False,
            _is_xpu=False,
            flatten_nested_list=lambda xs: [x for group in xs for x in group],
            _get_precomputed_embedding=lambda *a: None,
            _can_skip_pre_embed_feature_move=lambda *a: True,
            _acknowledge_deferred_cuda_ipc_cache_hits=lambda *a: None,
            embedding_cache=NS(get_single=self.cache.get, set=self.cache.__setitem__),
            host_offload_event=None,
            maybe_assert_sum=lambda mask, n, msg: self.check_count(mask, n, msg),
            logger=NS(warning=lambda msg: None),
            get_parallel=lambda: self.parallel,
            get_mm=lambda: NS(disable_dsv41_vision_dp=True),
            get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
            get_cp_padding_align_size=lambda: self.parallel.attn_cp_size,
            is_dsa_enable_prefill_cp=lambda: True,
            os=NS(environ={"SGLANG_DSV41_MULTIMODAL_CP8": "1"}),
            MULTIMODAL_CP8_ENV="SGLANG_DSV41_MULTIMODAL_CP8",
        )
        install(
            env,
            "managers/mm_schedule.py",
            [
                "_embedding_token_count",
                "_item_overlap",
                "_slice_item_chunk",
                "_move_items_to_device",
                "_batch_encode_per_image_misses",
                "_assemble_per_image_chunk",
                "get_embedding_chunk",
                "_get_chunked_embedding_by_item",
                "_get_chunked_prefill_embedding",
                "_get_multimodal_mask",
                "_count_mm_tokens_in_extend",
                "_adjust_embedding_length",
                "get_embedding_and_mask",
            ],
        )
        install(
            env, "managers/mm_utils.py", ["_scatter_mm_embedding", "embed_mm_inputs"]
        )
        install(
            env,
            "layers/cp/padding.py",
            ["pad_logical_token_to_physical", "pad_local_rows"],
        )
        install(
            env,
            "layers/cp/interleave.py",
            [
                "InterleaveCPStrategy.can_apply",
                "InterleaveCPStrategy.build_metadata",
                "InterleaveCPStrategy._interleave_shard",
                "InterleaveCPStrategy.shard_hidden_states",
                "InterleaveCPStrategy.shard_position_ids",
            ],
        )
        strategy_type = type(
            "CPUInterleave",
            (),
            {
                name: env[name]
                for name in (
                    "can_apply",
                    "build_metadata",
                    "_interleave_shard",
                    "shard_hidden_states",
                    "shard_position_ids",
                )
            },
        )
        self.strategy = strategy_type()
        self.strategy.cp_rank, self.strategy.cp_size = rank, 8
        env.update(
            get_cp_strategy=lambda: self.strategy, InterleaveContextParallelMetadata=NS
        )
        install(
            env,
            "layers/cp/utils.py",
            [
                "is_cp_active",
                "cp_shard_hidden_states",
                "cp_shard_position_ids",
                "cp_interleave_input_ids",
                "cp_shard_model_inputs",
            ],
        )
        install(
            env,
            MODEL,
            [
                "DeepseekV4ForCausalLM." + name
                for name in (
                    "prepare_language_model_inputs",
                    "_prepare_mm_embeddings",
                )
            ],
        )
        model_type = type(
            "CPUModel",
            (),
            {
                name: env[name]
                for name in (
                    "prepare_language_model_inputs",
                    "_prepare_mm_embeddings",
                )
            },
        )
        self.model = model_type()
        self.model.vision = object()
        self.model._vision_runtime = None
        self.model.config = NS(
            image_token_id=7, hidden_size=3, model_type="deepseek_v41",
            vision_n_layers=24, language_model_only=False,
        )
        self.model.pp_group = NS(is_last_rank=False)
        self.embedding = torch.nn.Embedding(100, 3)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(300).view(100, 3))
        self.embedding.register_forward_pre_hook(
            lambda module, args: self.text_ids.append(args[0].clone())
        )
        self.model.get_input_embeddings = lambda: self.embedding
        self.model.get_image_feature = self.encode
        install(
            env, CP_MM,
            ["multimodal_cp8_enabled", "validate_multimodal_cp8",
             "prepare_multimodal_cp_inputs"],
        )
        self.validate = env["validate_multimodal_cp8"]
        env["validate_multimodal_cp8"] = partial(
            self.validate, parallel=self.parallel, cp_strategy="interleave"
        )

    @staticmethod
    def check_count(mask, count, message):
        assert mask.sum().item() == count, message

    def encode(self, items):
        self.encodes.extend(i.hash for i in items)
        return [i.feature.clone() for i in items]

    def prepare(self, batch, **kwargs):
        return self.env["prepare_multimodal_cp_inputs"](self.model, batch, **kwargs)

    def run_cp(self, batch, **kwargs):
        ids, embeddings = self.prepare(batch, **kwargs)
        with self.env["cp_shard_model_inputs"](
            embeddings, batch.positions, batch, complete_input_ids=ids
        ) as (local_embeddings, positions, local_ids):
            self.calls.append(
                (local_ids.clone(), positions.clone(), local_embeddings.clone(),
                 batch.input_ids_global.clone())
            )
            return local_embeddings

    def batch(self, requests):
        ids, positions, mm, prefixes, lengths = [], [], [], [], []
        for prefix, length, items in requests:
            rows = torch.arange(length) % 20 + 10
            for item in items:
                start, end = item.offsets[0]
                lo, hi = max(start, prefix), min(end + 1, prefix + length)
                if lo < hi:
                    rows[lo - prefix : hi - prefix] = item.pad_value
            ids.append(rows)
            positions.append(torch.arange(prefix, prefix + length))
            mm.append(NS(mm_items=items) if items else None)
            prefixes.append(prefix)
            lengths.append(length)
        batch = NS(
            input_ids=torch.cat(ids),
            positions=torch.cat(positions),
            mm_inputs=mm,
            extend_prefix_lens_cpu=prefixes,
            extend_seq_lens_cpu=lengths,
            forward_mode=Mode(),
            contains_audio_inputs=lambda: False,
            contains_video_inputs=lambda: False,
        )
        batch.attn_cp_metadata = self.strategy.build_metadata(sum(lengths), lengths)
        batch.attn_cp_metadata.per_rank_logical_token = None
        self.env["pad_logical_token_to_physical"](batch.attn_cp_metadata)
        return batch


class TestMultimodalCP(unittest.TestCase):
    def test_mixed_requests_image_intersections_precede_cp_shard_and_padding(self):
        a, b = image(1, 2, 6), image(2, 0, 4)
        for rank in range(8):
            h = Harness(rank)
            batch = h.batch([(4, 5, [a]), (0, 2, []), (2, 4, [b])])
            original = batch.input_ids.clone()
            expected = h.embedding(original.clamp(max=99))
            expected[:4] = a.feature[2:6]
            expected[7:9] = b.feature[2:4]
            h.text_ids.clear()
            actual = h.run_cp(batch)
            physical = batch.attn_cp_metadata.per_rank_actual_token[rank]
            wanted = torch.zeros(physical, 3)
            wanted[: len(expected[rank::8])] = expected[rank::8]
            torch.testing.assert_close(actual, wanted)
            torch.testing.assert_close(batch.input_ids, original)
            self.assertFalse(hasattr(batch, "input_ids_global"))
            self.assertTrue(all(ids.max() < 100 for ids in h.text_ids))
            ids, positions, _, global_ids = h.calls[-1]
            mapped = original.masked_fill(original >= 1000, 7)
            padded = torch.zeros(physical * 8, dtype=torch.long)
            padded[: len(mapped)] = mapped
            torch.testing.assert_close(ids, padded[rank::8])
            torch.testing.assert_close(global_ids, padded.view(-1, 8).T.flatten())
            torch.testing.assert_close(
                positions[: len(batch.positions[rank::8])], batch.positions[rank::8]
            )

    def test_cross_chunk_uses_cached_complete_span_and_correct_remaining_rows(self):
        h, item = Harness(), image(3, 1, 7)
        first = h.batch([(0, 4, [item])])
        h.prepare(first)
        second = h.batch([(4, 5, [item])])
        h.prepare(second)
        self.assertEqual(h.encodes, [3])
        torch.testing.assert_close(second.mm_input_embeds[:4], item.feature[3:])
        torch.testing.assert_close(h.cache[3].embedding, item.feature)

    def test_explicit_embeddings_pass_through_and_image_conflict_raises(self):
        h = Harness()
        batch = h.batch([(0, 9, [])])
        provided = torch.arange(27).view(9, 3).float() + 900
        torch.testing.assert_close(
            h.run_cp(batch, input_embeds=provided)[:2], provided[::8]
        )
        self.assertEqual(h.text_ids, [])
        images = h.batch([(0, 9, [image(1, 2, 4)])])
        with self.assertRaisesRegex(ValueError, "Cannot combine"):
            h.run_cp(images, input_embeds=provided)

    def test_text_only_chunk_falls_back_to_vocab_embeddings(self):
        h, item = Harness(), image(3, 1, 7)
        h.prepare(h.batch([(0, 8, [item])]))
        batch = h.batch([(8, 9, [item])])
        original = batch.input_ids.clone()
        ids, embeddings = h.prepare(batch)
        torch.testing.assert_close(ids, original)
        torch.testing.assert_close(embeddings, h.embedding(original))
        torch.testing.assert_close(batch.input_ids, original)
        self.assertEqual(h.encodes, [3])

    def test_text_only_preparation_materializes_full_order_embeddings(self):
        h = Harness()
        batch = h.batch([(0, 9, [])])
        original = batch.input_ids.clone()
        ids, embeddings = h.prepare(batch)
        torch.testing.assert_close(ids, original)
        torch.testing.assert_close(embeddings, h.embedding(original))
        self.assertEqual(embeddings.device, ids.device)
        self.assertEqual(h.encodes, [])

    def test_short_prompt_preparation_preserves_full_order(self):
        h = Harness()
        item = image(1, 1, 2)
        batch = h.batch([(0, 3, [item])])
        original = batch.input_ids.clone()
        ids, embeddings = h.prepare(batch)
        torch.testing.assert_close(embeddings[1:], item.feature)
        torch.testing.assert_close(embeddings[:1], h.embedding(original[:1]))
        torch.testing.assert_close(ids, original.masked_fill(original >= 1000, 7))
        torch.testing.assert_close(batch.input_ids, original)

    def test_cp8_topology_and_checkpoint_boundaries(self):
        h = Harness()
        h.validate(h.model.config, parallel=h.parallel, cp_strategy="interleave")
        for changes in (
            {"pp_group": NS(world_size=2)},
            {"tp_group": NS(world_size=4)},
            {"attn_cp_size": 4},
            {"moe_ep_size": 1},
            {"attn_dp_size": 2},
        ):
            with self.subTest(changes=changes):
                parallel = NS(**(vars(h.parallel) | changes))
                with self.assertRaises(ValueError):
                    h.validate(h.model.config, parallel=parallel, cp_strategy="interleave")
        for strategy in ("zigzag", "none"):
            with self.subTest(strategy=strategy), self.assertRaises(ValueError):
                h.validate(h.model.config, parallel=h.parallel, cp_strategy=strategy)
        for changes in (
            {"model_type": "deepseek_v4"},
            {"vision_n_layers": 0},
            {"language_model_only": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                h.validate(NS(**(vars(h.model.config) | changes)),
                           parallel=h.parallel, cp_strategy="interleave")
        h.env["os"].environ.clear()
        with self.assertRaises(ValueError):
            h.prepare(h.batch([(0, 9, [])]))

    def test_audio_and_video_are_rejected_before_embedding(self):
        for modality in ("audio", "video"):
            with self.subTest(modality=modality):
                h = Harness()
                batch = h.batch([(0, 9, [image(1, 2, 4)])])
                setattr(batch, f"contains_{modality}_inputs", lambda: True)
                with self.assertRaises(ValueError):
                    h.prepare(batch)
                self.assertEqual(h.encodes, [])
                self.assertEqual(h.text_ids, [])

    def test_encoder_replay_cp2_cp4_cp8_needs_no_extra_env_and_preserves_ids(self):
        for cp_size in (2, 4, 8):
            for rank in range(cp_size):
                with self.subTest(cp_size=cp_size, rank=rank):
                    h = Harness(rank)
                    h.parallel.attn_cp_size = cp_size
                    h.parallel.tp_size = cp_size
                    h.parallel.tp_group.world_size = cp_size
                    h.parallel.moe_ep_size = cp_size
                    h.strategy.cp_size = cp_size
                    h.env["os"].environ.clear()
                    item = image(1, 120, 24)
                    batch = h.batch([(128, 128, [item])])
                    original = batch.input_ids.clone()
                    ids, embeddings = h.prepare(batch, encoder_replay=True)
                    torch.testing.assert_close(embeddings[:16], item.feature[8:])
                    with h.env["cp_shard_model_inputs"](
                        embeddings, batch.positions, batch, complete_input_ids=ids
                    ) as (local, positions, local_ids):
                        torch.testing.assert_close(local, embeddings[rank::cp_size])
                        torch.testing.assert_close(local_ids, ids[rank::cp_size])
                        torch.testing.assert_close(batch.cp_model_input_ids, ids)
                        torch.testing.assert_close(
                            positions, torch.arange(128, 256)[rank::cp_size]
                        )
                    torch.testing.assert_close(batch.input_ids, original)
                    self.assertFalse(hasattr(batch, "cp_model_input_ids"))
                    self.assertEqual(item.offsets, [(120, 143)])

    def test_full_order_embedding_shape_and_device_contract(self):
        for embeddings in (
            torch.zeros(8, 3),
            torch.zeros(9, 4),
            torch.zeros(9, 3, 1),
            torch.zeros(9, 3, device="meta"),
        ):
            with self.subTest(shape=embeddings.shape, device=embeddings.device):
                h = Harness()
                with self.assertRaises(ValueError):
                    h.prepare(h.batch([(0, 9, [])]), input_embeds=embeddings)
                self.assertEqual(h.encodes, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
