"""CPU-only tokenizer hint contracts without importing model execution backends."""

import ast
import asyncio
import importlib.util
import json
import sys
import threading
import time
import unittest
from array import array
from collections import defaultdict, namedtuple
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock, patch

import zmq

ROOT = Path(__file__).resolve().parents[4]
MANAGERS = ROOT / "python/sglang/srt/managers"
Handle = namedtuple("Handle", "rid attempt_id")


def _load_definition(path, name, class_name=None, globals_dict=None):
    tree = ast.parse(path.read_text())
    nodes = tree.body
    if class_name is not None:
        nodes = next(
            node for node in nodes if getattr(node, "name", None) == class_name
        ).body
    node = next(node for node in nodes if getattr(node, "name", None) == name)
    node.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    scope = {} if globals_dict is None else globals_dict
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope[name]


register_cpu_ci = _load_definition(
    ROOT / "python/sglang/test/ci/ci_register.py", "register_cpu_ci"
)
register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TokenizedRequest(NS):
    def __init__(self, **values):
        defaults = dict(
            rid="r",
            input_ids=array("q", range(17)),
            input_embeds=None,
            positional_embed_overrides=None,
            session_id=None,
            session_params=None,
            need_wait_for_mm_inputs=False,
            mm_inputs=None,
            sampling_params=NS(),
            return_logprob=False,
            logprob_start_len=-1,
            extra_key=None,
            lora_id=None,
            cache_salt=None,
            flexkv_tokenizer_ticket=None,
        )
        defaults.update(values)
        super().__init__(**defaults)


class Connector:
    def __init__(self):
        self.is_prefetch_leader = True
        self.prepared = []
        self.released = []
        self.bound = []
        self.probes = []

    def prepare_tokenizer_prefix(self, tokens, namespace):
        prefix = NS(tokens=tuple(tokens), namespace=namespace)
        self.prepared.append(prefix)
        return prefix

    def release_tokenizer_prefix(self, prefix):
        self.released.append(prefix)

    def bind_tokenizer_prefix(self, rid, prefix):
        self.bound.append((rid, prefix))

    def probe_tokenizer_prefix(self, prefix):
        return self.probe_tokenizer_prefixes([prefix])

    def probe_tokenizer_prefixes(self, prefixes):
        future = Future()
        self.probes.append((prefixes, future))
        return future


class Window:
    bootstrap_lookahead = 4

    def __init__(self):
        self.started = []
        self.adopted = []
        self.discarded = []

    def attach_tokenizer_inbox(self, inbox):
        self.inbox = inbox

    def has_tokenizer_attempt(self, handle):
        return False

    def start_tokenizer_jobs(self, candidates, connector):
        self.started.extend(candidates)

    def adopt_tokenizer_job(self, hint, req):
        self.adopted.append((hint, req))

    def discard_tokenizer_job(self, hint):
        self.discarded.append(hint)


class ArrayView:
    def __init__(self, values):
        self.values = values

    def __setitem__(self, key, value):
        start, stop, _ = key.indices(len(self.values))
        self.values[key] = array("q", [value]) * (stop - start)


class TestTokenizerPrefetch(unittest.TestCase):
    def setUp(self):
        self.values = dict(
            SGLANG_FLEXKV_TOKENIZER_PREFETCH=True,
            SGLANG_FLEXKV_ASYNC_PREFETCH=True,
            SGLANG_FLEXKV_EARLY_CPU_PEEK=False,
            SGLANG_FLEXKV_BOOTSTRAP_PREFETCH_LOOKAHEAD=4,
            SGLANG_FLEXKV_TOKENIZER_PREFETCH_CAPACITY=4,
            SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S=30.0,
        )
        env = ModuleType("sglang.srt.environ")
        env.envs = NS(
            **{key: NS(get=lambda key=key: self.values[key]) for key in self.values}
        )
        runtime = ModuleType("sglang.srt.runtime_context")
        self.parallel = NS(dp_size=1, pp_size=1)
        self.disagg = NS(disaggregation_mode="prefill")
        runtime.get_parallel = lambda: self.parallel
        runtime.get_disagg = lambda: self.disagg
        runtime.get_memory = lambda: NS(
            enable_flexkv=True, radix_cache_backend="flexkv"
        )
        io_struct = ModuleType("sglang.srt.managers.io_struct")
        io_struct.TokenizedGenerateReqInput = TokenizedRequest
        batch = ModuleType("sglang.srt.managers.schedule_batch")
        batch.Modality = NS(IMAGE="image", AUDIO="audio", VIDEO="video")
        batch.max_cacheable_prefix_len = _load_definition(
            MANAGERS / "schedule_batch.py", "max_cacheable_prefix_len"
        )
        base = ModuleType("sglang.srt.mem_cache.base_prefix_cache")
        base.CacheRequestHandle = Handle
        lifecycle = ModuleType(
            "sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle"
        )
        lifecycle._request_key = lambda handle: "%s:%s" % (
            handle.rid,
            handle.attempt_id,
        )
        mm = ModuleType("sglang.srt.managers.mm_utils")
        padding = _load_definition(
            MANAGERS / "mm_utils.py",
            "MultiModalityDataPaddingPatternMultimodalTokens",
            globals_dict=dict(
                MultiModalityDataPaddingPattern=object,
                assert_int64_array=lambda values, name: None,
                torch=NS(
                    frombuffer=lambda values, dtype: ArrayView(values), int64=None
                ),
                defaultdict=defaultdict,
                Modality=NS(IMAGE="image", AUDIO="audio", VIDEO="video"),
            ),
        )
        mm.MultiModalityDataPaddingPatternMultimodalTokens = padding
        name = "_flexkv_tokenizer_prefetch_test_module"
        self.modules = {
            "sglang.srt.environ": env,
            "sglang.srt.runtime_context": runtime,
            "sglang.srt.managers.io_struct": io_struct,
            "sglang.srt.managers.schedule_batch": batch,
            "sglang.srt.managers.mm_utils": mm,
            "sglang.srt.mem_cache.base_prefix_cache": base,
            "sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle": lifecycle,
        }
        self.patch = patch.dict(sys.modules, self.modules)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        spec = importlib.util.spec_from_file_location(
            name, MANAGERS / "flexkv_tokenizer_prefetch.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[name] = self.module
        spec.loader.exec_module(self.module)
        self.connector = Connector()
        self.window = Window()
        self.cache = NS(
            flexkv_connector=self.connector,
            flexkv_prefetch_window=self.window,
            swa_reprefill_tail_tokens=lambda: 0,
            cpu_prefix_probe=NS(batch_size=4, max_tokens=64),
            reset=Mock(),
        )
        self.cache.make_tokenizer_prefix_query = self.query
        self.inbox = self.module.TokenizerPrefetchInbox(self.cache, 300000)
        self.addCleanup(self.inbox.close)

    @staticmethod
    def query(ids, extra, salt, limit, rid):
        count = limit // 4 * 4
        return (rid, tuple(ids[:count]), (extra, salt)) if count else None

    def offer(self, rid="r", ids=None, extra=None, salt=None, limit=16):
        ids = array("q", range(17)) if ids is None else ids
        ticket = (7, time.monotonic_ns())
        self.inbox.offer(ticket, rid, ids, extra, salt, limit)
        return ticket

    def real_req(self, rid="r", **values):
        defaults = dict(
            cache_request_handle=Handle(rid, 0),
            origin_input_ids=array("q", range(17)),
            extra_key=None,
            cache_salt=None,
            session=None,
            output_ids=[],
            positional_embed_overrides=None,
            is_dllm=lambda: False,
            _compute_max_prefix_len=lambda length: length - 1,
        )
        defaults.update(values)
        return NS(**defaults)

    def sender(self):
        sender = object.__new__(self.module.TokenizerPrefetchSender)
        sender.pid = 9
        sender.last_stamp = 0
        sender.socket = NS(getsockopt=lambda option: zmq.POLLOUT, send_multipart=Mock())
        return sender

    def test_optin_and_topology(self):
        args = NS(scheduler_input_ipc_name="ipc:///tmp/flexkv-test")
        self.assertEqual(
            self.module.tokenizer_prefetch_endpoint(args),
            args.scheduler_input_ipc_name + ".flexkv",
        )
        self.values["SGLANG_FLEXKV_ASYNC_PREFETCH"] = False
        self.assertIsNone(self.module.tokenizer_prefetch_endpoint(args))
        self.values["SGLANG_FLEXKV_EARLY_CPU_PEEK"] = True
        self.values["SGLANG_FLEXKV_BOOTSTRAP_PREFETCH_LOOKAHEAD"] = 0
        self.assertIsNotNone(self.module.tokenizer_prefetch_endpoint(args))
        self.parallel.pp_size = 2
        self.assertIsNone(self.module.tokenizer_prefetch_endpoint(args))
        self.parallel.pp_size = 1
        self.parallel.dp_size = 2
        self.assertIsNone(self.module.tokenizer_prefetch_endpoint(args))
        self.parallel.dp_size = 1
        args.scheduler_input_ipc_name = "tcp://127.0.0.1:30000"
        self.assertIsNone(self.module.tokenizer_prefetch_endpoint(args))

    def test_packet_validation(self):
        stamp = time.monotonic_ns()
        good = [(7, stamp), "r", None, None, 16]
        frame = array("q", range(17)).tobytes()
        self.assertIsNotNone(
            self.inbox._decode_packet(json.dumps(good).encode(), frame)
        )
        ids = array("q", range(17))
        for buffer in (memoryview(ids), ids, zmq.Frame(frame)):
            decoded = self.inbox._decode_packet(json.dumps(good).encode(), buffer)
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded[2], ids)
        self.assertIsNone(
            self.inbox._decode_packet(json.dumps(good).encode(), memoryview(ids)[::2])
        )
        invalid = [
            [True, stamp],
            [7, -1],
            [7, stamp + 100_000_000_000],
        ]
        for ticket in invalid:
            packet = [ticket, "r", None, None, 16]
            self.assertIsNone(
                self.inbox._decode_packet(json.dumps(packet).encode(), frame)
            )
        for position, value in [
            (1, {}),
            (1, ""),
            (2, []),
            (3, "x" * 5000),
            (4, True),
            (4, 17),
            (4, 0),
        ]:
            packet = list(good)
            packet[position] = value
            self.assertIsNone(
                self.inbox._decode_packet(json.dumps(packet).encode(), frame)
            )
        for header, data in [
            (b"not json", frame),
            (b"[]", frame),
            (b"x" * 17000, frame),
            (json.dumps(good).encode(), b"123"),
        ]:
            self.assertIsNone(self.inbox._decode_packet(header, data))

    def test_adopt_before_and_after_probe(self):
        for completed in (False, True):
            rid = str(completed)
            ticket = self.offer(rid)
            future = self.connector.probes[-1][1]
            if completed:
                future.set_result(([12], [None]))
            hint = self.inbox.claim(ticket, rid=rid)
            req = self.real_req(rid)
            self.assertTrue(self.inbox.adopt(hint, req))
            self.assertIs(req.flexkv_tokenizer_prefix, hint.prefix)
            self.assertIs(req.flexkv_tokenizer_cpu_probe[1], future)
            self.assertEqual(len(self.window.adopted), int(completed) + 1)
        self.assertEqual(len(self.connector.probes), 2)

    def test_no_ticket_claim_closes_late_rid(self):
        self.inbox.claim(None, rid="r")
        self.offer()
        self.assertFalse(self.inbox.pending)
        self.assertFalse(self.connector.prepared)

    def test_claim_rejects_duplicate_and_late_ticket(self):
        ticket = self.offer()
        hint = self.inbox.claim(ticket, rid="r")
        self.inbox.offer(ticket, "r", hint.ids, None, None, 16)
        self.offer()
        self.assertFalse(self.inbox.pending)
        self.assertEqual(len(self.connector.prepared), 1)

    def test_discard_is_idempotent_and_adopted_hint_is_untouched(self):
        ticket = self.offer()
        hint = self.inbox.claim(ticket, "r")
        req = self.real_req()
        self.assertTrue(self.inbox.adopt(hint, req))
        self.assertTrue(self.inbox.adopt(hint, req))
        self.inbox.discard(hint)
        self.inbox.discard(hint)
        self.inbox.close()
        self.assertFalse(self.connector.released)
        self.assertFalse(self.window.discarded)
        self.assertFalse(req.flexkv_tokenizer_cpu_probe[1].cancelled())
        self.assertEqual(len(self.connector.bound), 1)

    def test_discard_before_adopt_releases_exactly_once(self):
        ticket = self.offer()
        hint = self.inbox.claim(ticket, "r")
        self.inbox.discard(hint)
        self.inbox.discard(hint)
        self.assertFalse(self.inbox.adopt(hint, self.real_req()))
        self.assertEqual(self.connector.released, [hint.prefix])
        self.assertEqual(self.window.discarded, [hint])
        self.assertFalse(self.connector.bound)

    def test_bind_failure_falls_back_and_discards_hint(self):
        ticket = self.offer()
        hint = self.inbox.claim(ticket, "r")
        self.connector.bind_tokenizer_prefix = Mock(
            side_effect=RuntimeError("unsupported")
        )
        with self.assertLogs(self.module.logger, level="ERROR"):
            self.assertFalse(self.inbox.adopt(hint, self.real_req()))
        self.inbox.discard(hint)
        self.assertEqual(self.connector.released, [hint.prefix])
        self.assertEqual(self.window.discarded, [hint])

    def test_reset_waits_for_local_query_and_rejects_old_result(self):
        entered = threading.Event()
        resume = threading.Event()
        original = self.cache.make_tokenizer_prefix_query

        def query(*args):
            entered.set()
            self.assertTrue(resume.wait(2))
            return original(*args)

        self.cache.make_tokenizer_prefix_query = query
        with ThreadPoolExecutor(max_workers=2) as executor:
            work = executor.submit(self.offer)
            self.assertTrue(entered.wait(2))
            reset = executor.submit(self.inbox.reset_cache)
            reset.result(timeout=2)
            self.cache.reset.assert_called_once()
            resume.set()
            work.result(timeout=2)
        self.cache.reset.assert_called_once()
        self.assertFalse(self.inbox.pending)
        self.assertEqual(len(self.connector.released), 1)

    def test_normal_request_claims_while_ingress_is_packing(self):
        entered = threading.Event()
        resume = threading.Event()
        original = self.cache.make_tokenizer_prefix_query

        def query(*args):
            entered.set()
            self.assertTrue(resume.wait(2))
            return original(*args)

        self.cache.make_tokenizer_prefix_query = query
        claiming = threading.Event()

        def claim():
            claiming.set()
            return self.inbox.claim(None, "r")

        with ThreadPoolExecutor(max_workers=2) as executor:
            work = executor.submit(self.offer)
            self.assertTrue(entered.wait(2))
            claimed = executor.submit(claim)
            self.assertTrue(claiming.wait(2))
            self.assertIsNone(claimed.result(timeout=2))
            self.assertFalse(work.done())
            resume.set()
            work.result(timeout=2)
        self.assertFalse(self.inbox.pending)
        self.assertEqual(len(self.connector.released), 1)

    def test_empty_and_default_adapter_namespaces_do_not_cross_adopt(self):
        for index, (hint_extra, request_extra) in enumerate(((None, ""), ("", None))):
            rid = "namespace" + str(index)
            ticket = self.offer(rid, extra=hint_extra)
            hint = self.inbox.claim(ticket, rid=rid)
            self.assertFalse(
                self.inbox.adopt(hint, self.real_req(rid, extra_key=request_extra))
            )
        self.assertFalse(self.connector.bound)
        self.assertEqual(len(self.connector.released), 2)

    def test_mismatch_attempt_namespace_ids_and_boundary(self):
        variants = [
            dict(cache_request_handle=Handle("r", 1)),
            dict(extra_key="other"),
            dict(cache_salt="other"),
            dict(origin_input_ids=array("q", [3] * 17)),
            dict(_compute_max_prefix_len=lambda length: 8),
            dict(session=object()),
            dict(output_ids=[1]),
            dict(is_dllm=lambda: True),
            dict(positional_embed_overrides=object()),
        ]
        for index, values in enumerate(variants):
            rid = "r" + str(index)
            ticket = self.offer(rid)
            hint = self.inbox.claim(ticket, rid=rid)
            self.assertFalse(self.inbox.adopt(hint, self.real_req(rid, **values)))
        self.assertFalse(self.connector.bound)
        self.assertEqual(len(self.connector.released), len(variants))

    def test_pending_budget_and_batch_fanout(self):
        items = [
            (
                (7, time.monotonic_ns() + index),
                str(index),
                array("q", range(17)),
                None,
                None,
                16,
            )
            for index in range(10)
        ]
        self.inbox.offer_batch(items)
        self.assertEqual(len(self.inbox.pending), self.inbox.limit)
        self.assertEqual(len(self.connector.probes), 1)
        prefixes, future = self.connector.probes[0]
        future.set_result(([8] * len(prefixes), [None] * len(prefixes)))
        for hint in self.inbox.pending.values():
            self.assertEqual(hint.cpu_future.result(), ([8], [None]))

    def test_bad_batch_result_is_future_error(self):
        items = [
            (
                (7, time.monotonic_ns() + index),
                str(index),
                array("q", range(17)),
                None,
                None,
                16,
            )
            for index in range(2)
        ]
        self.inbox.offer_batch(items)
        self.connector.probes[0][1].set_result(([8], [None]))
        for hint in self.inbox.pending.values():
            with self.assertRaises(ValueError):
                hint.cpu_future.result()

    def test_l2_backlog_and_long_prefix_do_not_gate_l3(self):
        self.inbox.waiting_queue_len = 129
        self.offer()
        self.assertTrue(self.window.started)
        self.assertFalse(self.connector.probes)
        self.inbox.waiting_queue_len = 0
        self.offer("long", array("q", range(262149)), limit=262148)
        self.assertEqual(len(self.window.started), 2)
        self.assertFalse(self.connector.probes)

    def test_l2_only_with_swa_tail_and_logprob_boundary(self):
        self.cache.flexkv_prefetch_window = None
        self.cache.swa_reprefill_tail_tokens = lambda: 8
        inbox = self.module.TokenizerPrefetchInbox(self.cache, 2000)
        self.addCleanup(inbox.close)
        ticket = (7, time.monotonic_ns())
        inbox.offer(ticket, "r", array("q", range(17)), "ns", "salt", 12)
        hint = inbox.claim(ticket, rid="r")
        self.assertEqual(hint.limit, 9)
        self.assertEqual(len(hint.prefix.tokens), 8)
        req = self.real_req(
            extra_key="ns", cache_salt="salt", _compute_max_prefix_len=lambda length: 12
        )
        self.assertTrue(inbox.adopt(hint, req))
        self.assertFalse(self.window.started)

    def test_expire_reset_and_close_release_prepared(self):
        ticket = self.offer()
        self.inbox.pending[ticket].stamp = time.monotonic_ns() - self.inbox.ttl_ns - 1
        old = self.inbox.pending.pop(ticket)
        self.inbox.pending[(ticket[0], old.stamp)] = old
        with self.inbox.lock:
            self.inbox.expire()
        self.assertEqual(len(self.connector.released), 1)
        ticket = self.offer("reset")
        future = self.connector.probes[-1][1]
        self.inbox.reset_cache()
        self.cache.reset.assert_called_once()
        self.assertTrue(future.cancelled())
        self.assertFalse(self.inbox.pending)
        self.inbox.offer(ticket, "reset", array("q", range(17)), None, None, 16)
        self.assertFalse(self.inbox.pending)
        self.offer("close")
        self.inbox.close()
        self.offer("closed")
        self.assertFalse(self.inbox.pending)

    def test_list_and_tuple_sender_preserve_normal_input_and_adopt(self):
        sender = self.sender()
        for container in (list, tuple):
            original = container(range(17))
            req = TokenizedRequest(rid=container.__name__, input_ids=original)
            self.assertTrue(sender.offer(req, None))
            self.assertIs(req.input_ids, original)
            self.assertEqual(list(req.input_ids), list(range(17)))
            frames = sender.socket.send_multipart.call_args.args[0]
            decoded = self.inbox._decode_packet(frames[0], frames[1])
            self.inbox.offer(*decoded)
            hint = self.inbox.claim(req.flexkv_tokenizer_ticket, req.rid)
            normal = self.real_req(req.rid, origin_input_ids=list(original))
            self.assertTrue(self.inbox.adopt(hint, normal))
            self.assertIsInstance(normal.origin_input_ids, list)

    def test_sequence_id_comparison_rejects_changed_tokens(self):
        expected = array("q", [1, 2, 3])
        self.assertTrue(self.module._same_token_ids([1, 2, 3], expected))
        self.assertTrue(self.module._same_token_ids((1, 2, 3), expected))
        for invalid in ([1, 2], [1, 2, 4], [1, 2, 3.0], [1, 2, "3"]):
            self.assertFalse(self.module._same_token_ids(invalid, expected))

    def test_sender_final_image_keys_preserve_unpadded_ids(self):
        sender = self.sender()
        req = TokenizedRequest(
            input_ids=array("q", [1, 2, 3, 4, 5]),
            mm_inputs=NS(
                mm_items=[NS(modality="image", pad_value=99, offsets=[(1, 2)])],
                im_token_id=2,
                audio_token_id=None,
                video_token_id=None,
            ),
        )
        self.assertTrue(sender.offer(req, NS(supports_flexkv_offset_padding=True)))
        frames = sender.socket.send_multipart.call_args.args[0]
        self.assertEqual(list(array("q", frames[1])), [1, 99, 99, 4, 5])
        self.assertEqual(list(req.input_ids), [1, 2, 3, 4, 5])
        self.assertEqual(list(req.mm_inputs.padded_input_ids), [1, 99, 99, 4, 5])
        req.mm_inputs.mm_items[0].pad_value = None
        self.assertFalse(sender.offer(req, NS(supports_flexkv_offset_padding=True)))
        self.assertIsNone(req.flexkv_tokenizer_ticket)

    def test_sender_exclusions_and_busy_channel(self):
        sender = self.sender()
        for values in [
            dict(session_id="s"),
            dict(session_params=object()),
            dict(input_embeds=[]),
            dict(positional_embed_overrides=[]),
            dict(need_wait_for_mm_inputs=True),
            dict(sampling_params=NS(regex="x")),
            dict(return_logprob=True, logprob_start_len=0),
        ]:
            self.assertFalse(sender.offer(TokenizedRequest(**values), None))
        sender.socket.send_multipart.side_effect = zmq.Again()
        req = TokenizedRequest()
        self.assertFalse(sender.offer(req, None))
        self.assertIsNone(req.flexkv_tokenizer_ticket)

    def test_send_one_and_batch_offer_before_transport(self):
        for batch in (False, True):
            events = []

            async def transport(items):
                events.append("transport")
                raise RuntimeError("stop before feature transport")

            manager = NS(
                _offer_flexkv_tokenizer_prefetch=lambda req: events.append("offer"),
                cuda_vmm_feature_transport=NS(
                    prepare_for_dispatch_async=transport, cancel_for_dispatch=Mock()
                ),
                positional_embeds_transport=NS(cancel_for_dispatch=Mock()),
            )
            method = _load_definition(
                MANAGERS / "tokenizer_manager.py",
                "_send_batch_request" if batch else "_send_one_request",
                class_name="TokenizerManager",
            )
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    method(
                        manager, [TokenizedRequest()] if batch else TokenizedRequest()
                    )
                )
            self.assertEqual(events, ["offer", "transport"])
            manager.positional_embeds_transport.cancel_for_dispatch.assert_called_once_with(
                []
            )

    def test_bootstrap_advance_and_prime_precede_first_poll(self):
        events = []
        method = _load_definition(
            ROOT / "python/sglang/srt/disaggregation/prefill.py",
            "pop_bootstrapped",
            class_name="PrefillBootstrapQueue",
            globals_dict=dict(
                poll_and_all_reduce_attn_cp_tp_group=lambda *args: events.append("poll")
                or []
            ),
        )
        cache = NS(
            flexkv_connector=NS(is_prefetch_leader=True),
            cpu_prefix_probe=object(),
            advance_cpu_prefix_probe=lambda requests: events.append("probe"),
            flexkv_prefetch_window=NS(
                bootstrap_lookahead=4,
                prime_bootstrap=lambda *args: events.append("prime"),
            ),
        )
        queue = NS(
            pp_size=1,
            queue=[NS(disagg_kv_sender=object())],
            scheduler=NS(
                tree_cache=cache,
                waiting_queue=[],
                attn_cp_cpu_group=None,
                attn_tp_cpu_group=None,
            ),
        )
        self.assertEqual(method(queue), [])
        self.assertEqual(events, ["probe", "prime", "poll"])
        events.clear()
        cache.flexkv_connector.is_prefetch_leader = False
        self.assertEqual(method(queue), [])
        self.assertEqual(events, ["poll"])


if __name__ == "__main__":
    unittest.main()
