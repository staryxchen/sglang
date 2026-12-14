"""CPU regressions for read-only pending prefix observations."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
    FlexKVCacheLifecycleMixin,
    _request_key,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def fingerprint(tree):
    def walk(node):
        return (
            id(node),
            tuple(node.key.raw_token_ids()),
            node.key.is_bigram,
            node.key.extra_key,
            node.key.cache_salt,
            node.lock_ref,
            node.last_access_time,
            node.hit_count,
            tuple(node.value) if node.value is not None else None,
            tuple((repr(key), walk(child)) for key, child in node.children.items()),
        )

    return (
        walk(tree.root_node),
        tree.evictable_size_,
        tree.protected_size_,
        tuple(sorted(id(node) for node in tree.evictable_leaves)),
        repr(tree.kv_events._queue),
    )


class TestGPUReadOnlyPeek(unittest.TestCase):
    def test_page_eagle_namespace_and_salt_without_tree_mutations(self):
        checked = 0
        for page in [1, 64]:
            for eagle in [False, True]:
                for namespace, salt in [
                    (None, None),
                    ("lora", None),
                    (None, "tenant"),
                    ("lora", "tenant"),
                ]:
                    tree = RadixCache.create_simulated(
                        page_size=page, enable_kv_cache_events=True
                    )
                    tree.is_eagle = eagle
                    ids = array("q", range(1025))
                    tree.insert(
                        InsertParams(key=RadixKey(ids, namespace, cache_salt=salt))
                    )
                    for end in [0, 1, 63, 64, 127, 512, 1025]:
                        query = RadixKey(
                            array("q", range(1100)),
                            namespace,
                            limit=end,
                            cache_salt=salt,
                        )
                        before = fingerprint(tree)
                        actual = tree.match_prefix_len_readonly(query)
                        self.assertEqual(fingerprint(tree), before)
                        expected = tree.match_prefix(
                            MatchPrefixParams(key=query)
                        ).device_prefix_len
                        self.assertEqual(actual, expected)
                        checked += 1
                    self.assertEqual(
                        tree.match_prefix_len_readonly(
                            RadixKey(ids, "other", cache_salt=salt)
                        ),
                        0,
                    )
                    self.assertEqual(
                        tree.match_prefix_len_readonly(
                            RadixKey(ids, namespace, cache_salt="different")
                        ),
                        0,
                    )
        self.assertEqual(checked, 112)


class TestL3Observation(unittest.TestCase):
    def setUp(self):
        self.req = SimpleNamespace(
            output_ids=[],
            session=None,
            cache_request_handle=CacheRequestHandle("request", 0),
        )
        self.rid = _request_key(self.req.cache_request_handle)
        self.cache = FlexKVCacheLifecycleMixin()
        self.cache.disable = False
        self.cache.flexkv_prefetch_window = None
        self.cache.flexkv_connector = SimpleNamespace(
            observed_l3_prefix_end=Mock(return_value=896),
            _prefetch_loaded_spans={self.rid: ((256, 512),)},
            peek_prefetch_attribution=Mock(return_value=(256, ((256, 512),))),
        )

    def test_ready_uses_absolute_span_end_and_never_pops_attribution(self):
        with envs.SGLANG_RADIX_FORCE_MISS.override(False):
            self.assertEqual(
                self.cache.observed_ready_prefetch_end(self.req, local=True), 512
            )
            self.assertEqual(
                self.cache.observed_l3_prefix_end(self.req, local=True), 896
            )
        self.assertEqual(
            self.cache.flexkv_connector._prefetch_loaded_spans[self.rid], ((256, 512),)
        )

    def test_disabled_force_miss_session_and_output_do_not_query(self):
        with envs.SGLANG_RADIX_FORCE_MISS.override(True):
            self.assertIsNone(self.cache.observed_l3_prefix_end(self.req, local=True))
        with envs.SGLANG_RADIX_FORCE_MISS.override(False):
            self.req.session = object()
            self.assertIsNone(self.cache.observed_l3_prefix_end(self.req, local=True))
            self.req.session = None
            self.req.output_ids = [1]
            self.assertIsNone(self.cache.observed_l3_prefix_end(self.req, local=True))
            self.req.output_ids = []
            self.req.positional_embed_overrides = object()
            self.assertIsNone(self.cache.observed_l3_prefix_end(self.req, local=True))
            self.req.positional_embed_overrides = None
            self.cache.disable = True
            self.assertIsNone(self.cache.observed_l3_prefix_end(self.req, local=True))
        self.cache.flexkv_connector.observed_l3_prefix_end.assert_not_called()

    def test_old_connector_and_local_bypass(self):
        with envs.SGLANG_RADIX_FORCE_MISS.override(False):
            self.cache.flexkv_connector = SimpleNamespace()
            self.assertEqual(self.cache.observed_l3_prefix_end(self.req, local=True), 0)
            self.cache.flexkv_connector = SimpleNamespace(
                observed_l3_prefix_end=Mock(side_effect=AssertionError("local bypass")),
                _prefetch_loaded_spans={self.rid: ((256, 512),)},
            )
            self.req.bypass_local_cache = True
            self.assertEqual(
                self.cache.observed_l3_prefix_end(self.req, local=True), 512
            )


class TestWaitingProbeReuse(unittest.TestCase):
    @staticmethod
    def _implementation():
        import ast
        import logging
        import time
        from array import array
        from contextlib import nullcontext
        from pathlib import Path

        root = Path(__file__).resolve().parents[4]
        radix_path = root / "python/sglang/srt/mem_cache/radix_cache.py"
        lifecycle_path = (
            root
            / "python/sglang/srt/mem_cache/storage/flexkv/flexkv_cache_lifecycle.py"
        )
        key_class = next(
            n
            for n in ast.parse(radix_path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "RadixKey"
        )
        lifecycle = next(
            n
            for n in ast.parse(lifecycle_path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "FlexKVCacheLifecycleMixin"
        )
        names = {
            "waiting_l1_probe_version",
            "_observed_waiting_device_prefix",
            "local_prefix_length",
            "prefetch_request",
            "_request_token_snapshot",
            "_match_token_snapshot",
        }
        lifecycle.body = [
            n
            for n in lifecycle.body
            if isinstance(n, ast.FunctionDef) and n.name in names
        ]
        lifecycle.bases = []
        import numpy as np
        from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
            _immutable_key_tokens,
        )

        namespace = {
            "np": np,
            "_immutable_key_tokens": _immutable_key_tokens,
            "array": array,
            "time": time,
            "SKIP_PREFETCH": False,
            "PROF": SimpleNamespace(
                stage=lambda name: nullcontext(),
                count=lambda *args: None,
                gauge=lambda *args: None,
            ),
            "logger": logging.getLogger(__name__),
            "_namespace_kwargs": lambda *args: {},
        }
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__", names=[ast.alias(name="annotations")], level=0
                ),
                key_class,
                lifecycle,
            ],
            type_ignores=[],
        )
        exec(
            compile(ast.fix_missing_locations(module), str(lifecycle_path), "exec"),
            namespace,
        )
        return namespace["FlexKVCacheLifecycleMixin"], array

    def _fixture(self):
        cls, array = self._implementation()
        cache = cls()
        cache.disable = False
        cache.page_size = 64
        cache.is_eagle = False
        cache.version = 1
        cache.waiting_l1_probe_version = lambda: cache.version
        cache.swa_reprefill_tail_tokens = lambda: 0
        cache.has_uncommitted_restore = lambda req: False
        cache.match_prefix_len_readonly = Mock(return_value=128)
        cache.match_prefix = Mock(side_effect=AssertionError("mutable match"))
        cache.flexkv_connector = object()
        cache._prefetch_full_tokens = Mock(return_value=7)
        req = SimpleNamespace(
            origin_input_ids=array("q", range(256)),
            output_ids=[],
            extra_key="adapter",
            cache_salt="tenant",
            positional_embed_overrides=None,
            _compute_max_prefix_len=lambda total: total,
            rid="request",
            cache_request_handle=object(),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.init_next_round_input = Mock()
        return cache, req

    def test_sort_metrics_and_prefetch_share_one_readonly_probe(self):
        cache, req = self._fixture()
        self.assertEqual(cache.local_prefix_length(req), 128)
        self.assertEqual(cache.prefetch_request(req), 7)
        self.assertEqual(cache.local_prefix_length(req), 128)
        cache.match_prefix_len_readonly.assert_called_once()
        cache.match_prefix.assert_not_called()
        self.assertEqual(cache._prefetch_full_tokens.call_args.args[2], 128)

    def test_full_device_hit_skips_prefetch_and_token_buffer_copy(self):
        cache, req = self._fixture()
        req.waiting_device_readonly_prefix_probe = (
            cache,
            1,
            256,
            0,
            "adapter",
            "tenant",
            256,
        )
        self.assertFalse(cache.prefetch_request(req))
        cache.match_prefix_len_readonly.assert_not_called()
        cache._prefetch_full_tokens.assert_not_called()

    def test_version_namespace_tail_and_output_invalidate_sort_probe(self):
        cache, req = self._fixture()
        req.waiting_device_readonly_prefix_probe = (
            cache,
            1,
            256,
            0,
            "adapter",
            "tenant",
            192,
        )
        self.assertEqual(cache._observed_waiting_device_prefix(req, 128, 0), 128)
        cache.version = 2
        self.assertIsNone(cache._observed_waiting_device_prefix(req, 256, 0))
        cache.version = 1
        self.assertIsNone(cache._observed_waiting_device_prefix(req, 256, 64))
        req.cache_salt = "other"
        self.assertIsNone(cache._observed_waiting_device_prefix(req, 256, 0))
        req.cache_salt = "tenant"
        req.output_ids = [1]
        self.assertIsNone(cache._observed_waiting_device_prefix(req, 256, 0))

    def test_changed_version_does_not_use_young_full_hit_for_prefetch(self):
        cache, req = self._fixture()
        req._waiting_l1_prefix_probe = (0, 256, 10.0)
        req._waiting_l1_prefix_probe_version = (cache, 1)
        cache.version = 2
        with patch("time.monotonic", return_value=10.1):
            self.assertEqual(cache.prefetch_request(req), 7)
        cache.match_prefix_len_readonly.assert_called_once()

    def test_limited_prefetch_probe_does_not_poison_full_prefix_observation(self):
        cache, req = self._fixture()
        cache.match_prefix_len_readonly.side_effect = lambda key: len(key)
        self.assertFalse(cache.prefetch_request(req, max_tokens=64))
        self.assertEqual(cache.local_prefix_length(req), 256)
        self.assertEqual(cache.match_prefix_len_readonly.call_count, 2)
        self.assertFalse(cache.prefetch_request(req))
        self.assertEqual(cache.match_prefix_len_readonly.call_count, 2)

    def test_page_aligned_sort_probe_reuses_for_ragged_prefix(self):
        cache, req = self._fixture()
        req._compute_max_prefix_len = lambda total: total - 1
        self.assertEqual(cache.local_prefix_length(req), 128)
        self.assertEqual(cache.local_prefix_length(req), 128)
        cache.match_prefix_len_readonly.assert_called_once()
        self.assertEqual(req._waiting_l1_prefix_probe_limit, 192)

    def test_plain_flexkv_without_version_override_can_prefetch(self):
        cache, req = self._fixture()
        del cache.waiting_l1_probe_version
        self.assertIsNone(cache.waiting_l1_probe_version())
        self.assertEqual(cache.prefetch_request(req), 7)
        cache.match_prefix_len_readonly.assert_called_once()

    def test_prefetch_key_honors_swa_tail_and_eagle_logical_length(self):
        for eagle in (False, True):
            cache, req = self._fixture()
            cache.is_eagle = eagle
            cache.swa_reprefill_tail_tokens = lambda: 64
            cache.match_prefix_len_readonly.return_value = 0
            self.assertEqual(cache.prefetch_request(req), 7)
            key = cache.match_prefix_len_readonly.call_args.args[0]
            expected = 128 if eagle else 192
            self.assertEqual(len(key), expected)
            from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
                _immutable_key_tokens,
            )

            tokens = cache._prefetch_full_tokens.call_args.args[1]
            self.assertEqual(tokens.tolist(), _immutable_key_tokens(key.raw_token_ids(), eagle).tolist())
            self.assertEqual(len(tokens), expected)
            self.assertFalse(tokens.flags.writeable)
            self.assertEqual(len(key.raw_token_ids()), expected + int(eagle))
            self.assertEqual(req._waiting_l1_prefix_probe_limit, expected)

    def test_metric_ttl_reuse_and_expiry_without_version(self):
        cache, req = self._fixture()
        cache.waiting_l1_probe_version = lambda: None
        req._waiting_l1_prefix_probe = (0, 192, 10.0)
        with patch("time.monotonic", return_value=10.1):
            self.assertEqual(cache._observed_waiting_device_prefix(req, 128, 0), 128)
        with patch("time.monotonic", return_value=10.6):
            self.assertIsNone(cache._observed_waiting_device_prefix(req, 256, 0))


class TestWaitingTokenEncoding(unittest.TestCase):
    def _fixture(self, eagle=False):
        cache = FlexKVCacheLifecycleMixin()
        cache.disable, cache.is_eagle, cache.page_size = False, eagle, 64
        cache.swa_reprefill_tail_tokens = lambda: 64
        cache.flexkv_connector = SimpleNamespace(supports_cache_namespace=True)
        req = SimpleNamespace(
            origin_input_ids=array("q", range(1024)), output_ids=[],
            session=None, positional_embed_overrides=None,
            extra_key="adapter", cache_salt="tenant", is_dllm=lambda: False,
            _compute_max_prefix_len=lambda total: total,
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        return cache, req

    def test_early_formal_and_tokenizer_share_swa_eagle_extent_and_encoding(self):
        import numpy as np
        import sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle as module

        for eagle in (False, True):
            cache, req = self._fixture(eagle)
            with patch.object(module, "_immutable_key_tokens", wraps=module._immutable_key_tokens) as encode:
                first = cache.make_early_cpu_prefix_query(req, "rid")
                second = cache.make_early_cpu_prefix_query(req, "rid")
                end = cache.prefetch_token_count(req)
                self.assertEqual(len(first[1]), end)
                self.assertTrue(np.shares_memory(first[1], second[1]))
                encode.assert_called_once()
                key = RadixKey(req.origin_input_ids, is_bigram=eagle, limit=960).page_aligned_view(64)
                formal = cache._match_token_snapshot(req, key)
                self.assertTrue(np.shares_memory(first[1], formal))
                tokenizer = cache.make_tokenizer_prefix_query(
                    req.origin_input_ids, req.extra_key, req.cache_salt, 1024, "rid",
                )
                self.assertEqual(first[1].tolist(), tokenizer[1].tolist())
                self.assertEqual(len(first[1]), 896 if eagle else 960)
                self.assertFalse(first[1].flags.writeable)
                if eagle:
                    self.assertEqual(first[1][1], (1 << 32) | 2)

    def test_adopted_tokenizer_snapshot_reused_and_identity_changes_invalidate(self):
        import numpy as np

        for eagle in (False, True):
            cache, req = self._fixture(eagle)
            query = cache.make_tokenizer_prefix_query(
                req.origin_input_ids, req.extra_key, req.cache_salt, 1024, "rid",
            )
            req.flexkv_tokenizer_prefix = SimpleNamespace(tokens=query[1], namespace=query[2])
            req.flexkv_tokenizer_prefix_source = (
                req.origin_input_ids, len(req.origin_input_ids), req.extra_key, req.cache_salt, eagle,
            )
            self.assertIs(cache.make_early_cpu_prefix_query(req, "rid")[1], query[1])
            req.origin_input_ids = array("q", range(1000, 2024))
            changed = cache.make_early_cpu_prefix_query(req, "rid")[1]
            self.assertFalse(np.shares_memory(changed, query[1]))
            self.assertEqual(changed[0], (1000 << 32) | 1001 if eagle else 1000)
            req.output_ids = array("q", [2024])
            self.assertIsNone(cache.make_early_cpu_prefix_query(req, "rid"))
            snapshot = cache._request_token_snapshot(req, 1024, eagle)
            req.output_ids.append(2025)
            updated = cache._request_token_snapshot(req, 1025, eagle)
            self.assertFalse(np.shares_memory(snapshot, updated))
            self.assertEqual(updated[-1], (2024 << 32) | 2025 if eagle else 2024)


if __name__ == "__main__":
    unittest.main()
