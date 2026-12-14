"""CPU-only tests of CAKE scheduling and synchronous shared Engram entry points.

Run this file directly with stdlib Python, or collect it in the normal CPU CI.
AST extraction avoids importing CUDA-only CAKE dependencies on a CPU machine;
the methods under test are read from this worktree, not copied implementations.
"""

import ast
import copy
import json
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

if __name__ == "__main__":
    BaseTestCase = unittest.TestCase
else:
    from sglang.test.ci.ci_register import register_cpu_ci
    from sglang.test.test_utils import CustomTestCase

    register_cpu_ci(est_time=3, suite="base-a-test-cpu")
    BaseTestCase = CustomTestCase

ROOT = Path(__file__).resolve().parents[4]
SRT = ROOT / "python/sglang/srt"
CAKE = ast.parse((SRT / "models/deepseek_v4_cake_megamoe.py").read_text())
ENGRAM = ast.parse((SRT / "layers/engram.py").read_text())


def load_function(tree, name, namespace, cls=None):
    body = tree.body
    if cls:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = copy.deepcopy(
        next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    )
    fn.returns = None
    for arg in fn.args.args + fn.args.kwonlyargs:
        arg.annotation = None
    fn.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, "worktree_method", "exec"), namespace)
    return namespace[name]


class Flag:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def environment(parity=True):
    return NS(
        SGLANG_DSV41_CAKE_OFFLOAD_PARITY=Flag(parity),
        SGLANG_OPT_DSV41_ENGRAM_PREFETCH=Flag(False),
        SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS_BY_RANK=Flag(""),
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY=Flag(False),
        SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY=Flag(True),
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS=Flag(0),
        SGLANG_DSV41_CUDA_CPU_OWNED_SWA_PAGES=Flag(False),
        SGLANG_DSV41_CUDA_TRACK_FULL_PAGE_USE=Flag(False),
    )


class FakeCuda:
    def __init__(self):
        self.events = []
        self.capturing = False
        self.main = NS(
            name="main", wait_event=lambda ev: self.events.append(("main_wait", ev))
        )
        self.copy = NS(
            name="copy", wait_event=lambda ev: self.events.append(("copy_wait", ev))
        )
        self.active = self.main

    def current_stream(self):
        return self.active

    def is_current_stream_capturing(self):
        return self.capturing

    def Event(self):
        event = NS()
        event.record = lambda stream: self.events.append(("record", event, stream.name))
        return event

    @contextmanager
    def stream(self, stream):
        old = self.active
        self.active = stream
        try:
            yield
        finally:
            self.active = old


def make_stager(first, parity=True):
    cuda = FakeCuda()
    namespace = {
        "torch": NS(
            cuda=cuda, profiler=NS(record_function=lambda name: nullcontext())
        ),
        "_OFFLOAD_FIELDS": ("weight",),
    }
    methods = {
        name: load_function(CAKE, name, namespace, "_CakeWeightStager")
        for name in (
            "begin_forward", "before_layer", "after_layer", "_prefetch",
            "before_compute", "after_compute",
        )
    }
    stager = type("StagerUnderTest", (), methods)()
    stager.parity = parity
    stager.initialized = True
    stager.forward_active = False
    stager.owner = stager.reader = None
    stager.current_layer = -1
    stager.layer_ids = tuple(range(first, 20, 2))
    stager.next_layer = {
        n: stager.layer_ids[(i + 1) % len(stager.layer_ids)]
        for i, n in enumerate(stager.layer_ids)
    }
    stager.copy_stream = cuda.copy
    stager.ready, stager.consumed = cuda.Event(), cuda.Event()
    stager.consumed.record(cuda.main)
    copies = []

    def copy_weight(source, non_blocking):
        assert non_blocking
        assert cuda.active is cuda.copy
        copies.append((source, stager.current_layer))
        cuda.events.append(("copy", source))

    pack = NS(data_ptr=lambda: 123, copy_=copy_weight)
    stager.pack = {"weight": pack}
    stager.host = {n: {"weight": n} for n in stager.layer_ids}
    return stager, NS(_transformed=NS(weight=pack)), copies, cuda


class TestCakeParity(BaseTestCase):
    def parse(self, env, num_layers=40, size=8):
        scope = {"envs": env, "json": json, "_EP_SIZE": 8,
                 "_offload_layer_ids": lambda count: (1, 3)}
        return load_function(CAKE, "_rank_offload_layer_ids", scope)(num_layers, size)

    def test_default_and_explicit_parity_mapping(self):
        env = environment()
        expected = tuple(tuple(range(r % 2, 20, 2)) for r in range(8))
        self.assertEqual(self.parse(env), expected)
        env.SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS_BY_RANK.value = json.dumps(
            {str(r): list(reversed(expected[r])) for r in range(8)}
        )
        self.assertEqual(self.parse(env), expected)
        self.assertEqual(set(expected[0]) | set(expected[1]), set(range(20)))
        self.assertFalse(set(expected[0]) & set(expected[1]))

    def test_bad_topology_and_async_rejected(self):
        for count, size in ((19, 8), (40, 4)):
            with self.assertRaises(ValueError):
                self.parse(environment(), count, size)
        env = environment()
        env.SGLANG_OPT_DSV41_ENGRAM_PREFETCH.value = True
        with self.assertRaisesRegex(ValueError, "synchronous Engram"):
            self.parse(env)

    def test_wrong_and_malformed_mapping(self):
        good = {str(r): list(range(r % 2, 20, 2)) for r in range(8)}
        bad_cases = ["{" , "{}", "x" * 4097, '{"0": [0], "0": [2]}']
        for replacement in ([1, 3, 5, 7, 9, 11, 13, 15, 17, 19], [0, 0], [True], [20]):
            mapping = dict(good)
            mapping["0"] = replacement
            bad_cases.append(json.dumps(mapping))
        for value in bad_cases:
            with self.subTest(value=value):
                env = environment()
                env.SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS_BY_RANK.value = value
                with self.assertRaises(ValueError):
                    self.parse(env)

    def test_legacy_mapping_unchanged(self):
        env = environment(False)
        self.assertEqual(self.parse(env), ((1, 3),) * 8)
        env.SGLANG_DSV41_CAKE_OFFLOAD_LAYER_IDS_BY_RANK.value = json.dumps(
            {str(r): [0, 2] for r in range(8)}
        )
        with self.assertRaises(ValueError):
            self.parse(env)

    def test_twelve_forwards_and_gpu_boundary(self):
        for first in (0, 1):
            st, cake, copies, cuda = make_stager(first)
            for _ in range(12):
                previous = len(copies)
                st.begin_forward()
                self.assertEqual(len(copies), previous)
                for layer in range(40):
                    st.before_layer(layer)
                    if layer in st.layer_ids:
                        st.before_compute(layer, cake)
                        self.assertEqual(cuda.events[-1], ("main_wait", st.ready))
                        st.after_compute(layer)
                    if first == 0 and layer == 18:
                        self.assertIsNone(st.owner)
                        cuda.events.append(("layer18_complete",))
                    st.after_layer(layer)
                self.assertFalse(st.forward_active)
                self.assertIsNone(st.reader)
                self.assertEqual(st.owner, 0 if first == 0 else None)
            self.assertTrue(all(source < 20 for _, source in copies))
            if first == 0:
                self.assertEqual(copies.count((0, 0)), 1)
                self.assertEqual(copies.count((0, 18)), 12)
                for i, event in enumerate(cuda.events):
                    if event[0] == "layer18_complete":
                        self.assertEqual(cuda.events[i + 1][0], "record")
                        boundary = cuda.events[i + 1][1]
                        self.assertEqual(cuda.events[i + 2], ("copy_wait", st.consumed))
                        self.assertEqual(cuda.events[i + 3], ("copy_wait", boundary))
                        self.assertEqual(cuda.events[i + 4], ("copy", 0))
            else:
                self.assertEqual(copies.count((1, 0)), 12)
                self.assertNotIn((1, 19), copies)
            for target in st.layer_ids[1:]:
                self.assertEqual(copies.count((target, target - 2)), 12)

    def test_legacy_wrap_still_happens(self):
        st, cake, copies, _ = make_stager(1, parity=False)
        for _ in range(2):
            st.begin_forward()
            for layer in st.layer_ids:
                st.before_compute(layer, cake)
                st.after_compute(layer)
            self.assertEqual(st.owner, 1)
            self.assertFalse(st.forward_active)
        self.assertEqual(sum(target == 1 for target, _ in copies), 3)

    def test_invalid_owner_and_address(self):
        st, cake, _, cuda = make_stager(1)
        cuda.capturing = True
        with self.assertRaises(RuntimeError):
            st.begin_forward()
        cuda.capturing = False
        st.owner = 1
        with self.assertRaises(RuntimeError):
            st.begin_forward()
        st.owner = None
        st.begin_forward()
        with self.assertRaises(RuntimeError):
            st.begin_forward()
        st.before_layer(0)
        with self.assertRaises(RuntimeError):
            st.before_compute(3, cake)
        with self.assertRaises(RuntimeError):
            st.after_compute(1)
        with self.assertRaises(RuntimeError):
            st.before_compute(1, NS(_transformed=NS(weight=NS(data_ptr=lambda: 124))))

    def test_cross_rank_mode_or_failure_rejected(self):
        class Signature:
            def __init__(self, values): self.values = list(values)
            def __getitem__(self, index): return NS(item=lambda: self.values[index])
        for case in ("valid", "mismatch", "serial_mismatch", "master_mismatch", "owner_mismatch", "tracking_mismatch", "min_mismatch", "negative_min", "overflow_min", "remote_error", "local_error"):
            env = environment()
            if case == "local_error":
                env.SGLANG_OPT_DSV41_ENGRAM_PREFETCH.value = True
            if case == "negative_min":
                env.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.value = -1
            if case == "overflow_min":
                env.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.value = 1 << 63
            def gather(outputs, signature, group):
                self.assertEqual(len(signature.values), 11)
                for output in outputs:
                    output.values = list(signature.values)
                if case == "mismatch": outputs[-1].values[1] ^= 1
                if case == "serial_mismatch": outputs[-1].values[1] ^= 1 << 2
                if case == "master_mismatch": outputs[-1].values[1] ^= 1 << 3
                if case == "owner_mismatch": outputs[-1].values[1] ^= 1 << 4
                if case == "tracking_mismatch": outputs[-1].values[1] ^= 1 << 5
                if case == "min_mismatch": outputs[-1].values[2] = 1024
                if case == "remote_error": outputs[-1].values[0] = -1
            scope = {"envs": env, "json": json, "_EP_SIZE": 8,
                     "torch": NS(int64="int64", tensor=lambda v, **k: Signature(v),
                                 empty_like=lambda v: Signature([0] * len(v.values)),
                                 equal=lambda a, b: a.values == b.values),
                     "dist": NS(all_gather=gather)}
            load_function(CAKE, "_rank_offload_layer_ids", scope)
            validate = load_function(CAKE, "_validated_offload_layer_ids", scope)
            group = NS(world_size=8, rank_in_group=1, cpu_group=object())
            if case == "valid":
                self.assertEqual(validate(40, group), tuple(range(1, 20, 2)))
            else:
                with self.assertRaises(ValueError): validate(40, group)

    def test_real_model_hooks_surround_whole_layer(self):
        tree = ast.parse((SRT / "models/deepseek_v4.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Model")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_layers_hc_pre_from_prev")
        loop = next(n for n in fn.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "i")
        def contains(node, name):
            return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name for n in ast.walk(node))
        before = next(i for i, n in enumerate(loop.body) if contains(n, "before_layer"))
        compute = next(i for i, n in enumerate(loop.body) if contains(n, "forward_hc_pre_from_prev"))
        after = next(i for i, n in enumerate(loop.body) if contains(n, "after_layer"))
        self.assertLess(before, compute)
        self.assertGreater(after, compute)


class TestSynchronousSharedEngram(BaseTestCase):
    def test_cp_hash_padding_accepts_a_single_shape(self):
        tree = ast.parse((SRT / "models/deepseek_v4.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4Model")
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_layers_hc_pre_from_prev")
        call = next(n for n in ast.walk(fn) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == "new_zeros"
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == "hash_ids")
        expression = compile(ast.fix_missing_locations(ast.Expression(body=call)), "padding", "eval")
        for rows in (0, 1, 4095):
            hashes = NS(shape=(rows, 2, 24), new_zeros=lambda size: size)
            self.assertEqual(eval(expression, {"hash_ids": hashes, "pad_rows": 1}), (1, 2, 24))

    def test_shared_lookup_never_uses_collectives(self):
        def unexpected(*args, **kwargs):
            self.fail("Shared lookup must return before any collective or parallel lookup")
        gather = Mock()
        scope = {"engram_gather": gather, "FP8_BLOCK_SIZE": 32,
                 "get_parallel": unexpected, "attn_cp_all_gather_into_tensor": unexpected,
                 "tensor_model_parallel_all_reduce": unexpected, "is_cuda": unexpected}
        forward = load_function(ENGRAM, "forward", scope, "EngramEmbedding")
        for count in (0, 1, 4096):
            gather.reset_mock()
            flat = object()
            indices = NS(shape=(count, 24), reshape=lambda *a: flat)
            out_view = object()
            out = NS(view=lambda *a: out_view)
            embedding = NS(_shared=True, tp_size=8, dim=256, num_embeddings=103,
                           _empty=lambda ids: out, _table_ptrs=lambda: (100, 200))
            self.assertIs(forward(embedding, indices, cp_all_tokens=True), out)
            if count:
                gather.assert_called_once_with(100, 200, flat, out_view, 256, 32, row_hi=103)
            else:
                gather.assert_not_called()

    def test_shared_loader_writes_global_shard(self):
        fn = load_function(ENGRAM, "_load_rows", {}, "EngramEmbedding")
        for shared in (True, False):
            ranges = []
            src = NS()
            class Source:
                def __getitem__(self, index): ranges.append(("source", index)); return src
            class Destination:
                def __getitem__(self, index): ranges.append(("destination", index)); return self
                def copy_(self, value): self.value = value
            dest = Destination()
            host = NS(dirty=False)
            embed = NS(row_start=26, rows=13, _shared=shared, host_table=host)
            fn(embed, NS(data=dest), Source())
            self.assertIs(dest.value, src)
            self.assertTrue(host.dirty)
            self.assertIn(("source", slice(26, 39)), ranges)
            self.assertEqual(("destination", slice(26, 39)) in ranges, shared)

    def test_shared_thp_mapping_offset_agreement(self):
        class Whole:
            def data_ptr(self): return 4096
            def __getitem__(self, view): return view
        mm = NS(madvise=lambda advice: None)
        scope = {"_THP_SIZE": 2097152, "torch": NS(uint8=object(), frombuffer=lambda *a, **k: Whole()),
                 "mmap": NS(MAP_SHARED=1, PROT_READ=2, PROT_WRITE=4, MADV_HUGEPAGE=5, mmap=lambda *a, **k: mm)}
        fn = load_function(ENGRAM, "_map_thp", scope, "_HostTable")
        offset = 2097152 - 4096
        for mismatch in (False, True):
            table = NS(layout="shared", _open_shared_fd=lambda *a: 5,
                       group=NS(world_size=8, rank_in_group=0,
                                broadcast_object=lambda value, src: offset + int(mismatch and src == 7)))
            if mismatch:
                with self.assertRaisesRegex(RuntimeError, "different file offsets"):
                    fn(table, 10000, "test")
            else:
                fn(table, 10000, "test")
                self.assertEqual(table.nbytes, 2097152)
                self.assertEqual(table.bytes, slice(offset, offset + table.nbytes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
