"""Actual tokenizer/Req/IPC contracts with a controlled CPU prefix backend."""

import os
import pickle
import tempfile
import time
import unittest
from array import array
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.managers.flexkv_cpu_prefix_probe import FlexKVCpuPrefixProbe
from sglang.srt.managers.flexkv_tokenizer_prefetch import (
    TokenizerPrefetchInbox,
    TokenizerPrefetchSender,
)
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
    Req,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
    FlexKVCacheLifecycleMixin,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class ControlledPrefixConnector:
    is_prefetch_leader = True
    supports_cache_namespace = True

    def __init__(self):
        self.bound = {}
        self.released = []
        self.probe_count = 0

    def prepare_tokenizer_prefix(self, tokens, namespace):
        return NS(tokens=tuple(tokens), namespace=namespace)

    def bind_tokenizer_prefix(self, rid, prefix):
        self.bound[rid] = prefix

    def release_tokenizer_prefix(self, prefix):
        self.released.append(prefix)
        self.bound = {
            rid: value for rid, value in self.bound.items() if value is not prefix
        }

    def release_prepared_cpu_prefix(self, rid):
        self.bound.pop(rid, None)

    def probe_tokenizer_prefix(self, prefix):
        return self.probe_tokenizer_prefixes([prefix])

    def probe_tokenizer_prefixes(self, prefixes):
        self.probe_count += 1
        future = Future()
        future.set_result(
            (
                [min(8, len(prefix.tokens)) for prefix in prefixes],
                [None] * len(prefixes),
            )
        )
        return future


class TestTokenizerPrefetchIntegration(unittest.TestCase):
    def setUp(self):
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        overrides = patch.dict(
            os.environ,
            {
                "SGLANG_MM_BUFFER_SIZE_MB": "0",
                "SGLANG_FLEXKV_TOKENIZER_PREFETCH_CAPACITY": "4",
            },
        )
        overrides.start()
        self.addCleanup(overrides.stop)
        self.connector = ControlledPrefixConnector()
        self.cache = FlexKVCacheLifecycleMixin()
        self.cache.flexkv_connector = self.connector
        self.cache.flexkv_prefetch_window = None
        self.cache.page_size = 4
        self.cache.disable = False
        self.cache.is_eagle = False
        self.cache.cpu_prefix_probe = FlexKVCpuPrefixProbe(self.connector, 4, 1024, 30)
        directory = tempfile.TemporaryDirectory(prefix="flexkv-hint-test-")
        self.addCleanup(directory.cleanup)
        endpoint = "ipc://" + os.path.join(directory.name, "hints")
        self.inbox = TokenizerPrefetchInbox.start(self.cache, 2000, endpoint)
        self.addCleanup(self.inbox.close)
        self.sender = TokenizerPrefetchSender(endpoint, 4)
        self.addCleanup(self.sender.close)

    @staticmethod
    def tokenized(ids, rid="r", mm=None, **values):
        return TokenizedGenerateReqInput(
            rid=rid,
            input_text=None,
            input_ids=ids,
            input_embeds=None,
            mm_inputs=mm,
            token_type_ids=None,
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            **values,
        )

    def receive_hint(self, tokenized, processor=None):
        deadline = time.monotonic() + 3
        while not self.sender.offer(tokenized, processor):
            if time.monotonic() >= deadline:
                self.fail("Tokenizer hint socket did not become writable")
            self.sender.socket.poll(20)
        while time.monotonic() < deadline:
            with self.inbox.lock:
                if tokenized.flexkv_tokenizer_ticket in self.inbox.pending:
                    return self.inbox.claim(
                        tokenized.flexkv_tokenizer_ticket, rid=tokenized.rid
                    )
            time.sleep(0.005)
        self.fail("Local tokenizer hint was not received")

    @staticmethod
    def req(tokenized, ids):
        req = Req(
            tokenized.rid,
            tokenized.input_text,
            ids,
            tokenized.sampling_params,
            extra_key=tokenized.extra_key,
            cache_salt=tokenized.cache_salt,
        )
        req.return_logprob = tokenized.return_logprob
        req.logprob_start_len = tokenized.logprob_start_len
        return req

    def test_actual_tokenizer_builder_outputs_owned_array(self):
        obj = GenerateReqInput(
            rid="builder",
            input_ids=list(range(17)),
            sampling_params={},
            bootstrap_room=1,
        )
        obj.normalize_batch_and_arguments()
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.preferred_sampling_params = {}
        manager.sampling_params_class = SamplingParams
        manager.tokenizer = None
        manager.model_config = NS(vocab_size=32000)
        manager.rid_to_state = {obj.rid: NS(time_stats=Mock())}
        tokenized = manager._create_tokenized_object(obj, None, obj.input_ids)
        self.assertIsInstance(tokenized.input_ids, array)
        self.assertEqual(tokenized.input_ids.typecode, "q")
        self.assertIsNot(tokenized.input_ids, obj.input_ids)
        hint = self.receive_hint(tokenized)
        tokenized.time_stats = None
        decoded = msgpack_decode(msgpack_encode(tokenized))
        req = self.req(decoded, decoded.input_ids)
        self.assertTrue(self.inbox.adopt(hint, req))
        self.cache.advance_cpu_prefix_probe([req])
        self.assertEqual(self.cache.observed_cpu_prefix_end(req, local=True), 8)
        self.assertEqual(self.connector.probe_count, 1)

    def test_list_normal_pickle_wire_and_real_req_are_unchanged(self):
        original = list(range(17))
        tokenized = self.tokenized(original, extra_key="ns", cache_salt="salt")
        hint = self.receive_hint(tokenized)
        self.assertIs(tokenized.input_ids, original)
        decoded = pickle.loads(pickle.dumps(tokenized))
        self.assertIsInstance(decoded.input_ids, list)
        self.assertEqual(decoded.input_ids, original)
        req = self.req(decoded, decoded.input_ids)
        self.assertIsInstance(req, Req)
        self.assertTrue(self.inbox.adopt(hint, req))
        self.assertIsInstance(req.origin_input_ids, list)
        self.inbox.discard(hint)
        self.assertFalse(self.connector.released)

    def test_actual_mm_fields_codec_and_scheduler_padding_match(self):
        item = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(1, 2)])
        item.set_hash(0x1234)
        mm = MultimodalProcessorOutput(mm_items=[item], im_token_id=2)
        original = [1, 2, 2, 4, 5]
        tokenized = self.tokenized(original, mm=mm)
        hint = self.receive_hint(tokenized, NS(supports_flexkv_offset_padding=True))
        self.assertIs(tokenized.input_ids, original)
        self.assertEqual(
            list(mm.padded_input_ids), [1, item.pad_value, item.pad_value, 4, 5]
        )
        decoded = pickle.loads(pickle.dumps(tokenized))
        image_inputs = MultimodalInputs.from_processor_output(decoded.mm_inputs)
        self.assertEqual(list(image_inputs.padded_input_ids), list(mm.padded_input_ids))
        req = self.req(decoded, array("q", decoded.input_ids))
        self.assertTrue(
            Scheduler._try_apply_padded_mm_input_ids(decoded, req, image_inputs)
        )
        self.assertEqual(list(req.origin_input_ids), list(hint.ids))
        self.assertTrue(self.inbox.adopt(hint, req))

    def test_scheduler_initialization_calls_inbox_after_disaggregation(self):
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(Scheduler.__init__)))
        calls = [
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
        ]
        self.assertIn("init_flexkv_tokenizer_prefetch", calls)
        self.assertLess(
            calls.index("init_disaggregation"),
            calls.index("init_flexkv_tokenizer_prefetch"),
        )
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_flexkv = True
        scheduler.tree_cache = self.cache
        scheduler.max_req_input_len = 2000
        with (
            patch(
                "sglang.srt.managers.flexkv_tokenizer_prefetch.tokenizer_prefetch_endpoint",
                return_value="ipc:///test",
            ),
            patch.object(
                TokenizerPrefetchInbox, "start", return_value=self.inbox
            ) as start,
        ):
            scheduler.init_flexkv_tokenizer_prefetch(object())
        start.assert_called_once_with(self.cache, 2000, "ipc:///test")
        self.assertIs(scheduler.flexkv_tokenizer_inbox, self.inbox)

    def test_optional_scheduler_hint_startup_gates_and_ipc_failure_fallback(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.enable_flexkv = True
        scheduler.tree_cache = self.cache
        scheduler.max_req_input_len = 2000
        with (
            patch(
                "sglang.srt.managers.flexkv_tokenizer_prefetch.tokenizer_prefetch_endpoint",
                return_value="ipc:///test",
            ),
            patch.object(
                TokenizerPrefetchInbox, "start", side_effect=OSError("endpoint busy")
            ) as start,
        ):
            scheduler.init_flexkv_tokenizer_prefetch(object())
            self.assertIsNone(scheduler.flexkv_tokenizer_inbox)
            start.assert_called_once()
            start.reset_mock()
            for disabled, dllm in ((True, None), (False, object())):
                self.cache.disable = disabled
                scheduler.dllm_config = dllm
                scheduler.init_flexkv_tokenizer_prefetch(object())
                start.assert_not_called()
            self.cache.disable = False
            scheduler.dllm_config = None
            self.cache.flexkv_connector = NS(is_prefetch_leader=True)
            scheduler.init_flexkv_tokenizer_prefetch(object())
            start.assert_not_called()
            self.cache.flexkv_connector = self.connector

    def test_actual_scheduler_request_adopts_hint_before_queueing(self):
        from sglang.srt.disaggregation.utils import DisaggregationMode

        tokenized = self.tokenized(
            array("q", range(17)), rid="scheduler", bootstrap_room=1
        )
        deadline = time.monotonic() + 3
        while not self.sender.offer(tokenized, None):
            if time.monotonic() >= deadline:
                self.fail("hint did not connect")
            time.sleep(0.005)
        while tokenized.flexkv_tokenizer_ticket not in self.inbox.pending:
            if time.monotonic() >= deadline:
                self.fail("hint did not arrive")
            time.sleep(0.005)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.flexkv_tokenizer_inbox = self.inbox
        scheduler.model_config = NS(hf_eos_token_id={1}, vocab_size=32000)
        scheduler.disaggregation_mode = DisaggregationMode.PREFILL
        scheduler.enable_session_radix_cache = False
        scheduler.metrics_reporter = NS(enable_metrics=False)
        scheduler.tokenizer = None
        scheduler.dllm_config = None
        scheduler._maybe_namespace_elastic_radix_cache = Mock()
        scheduler.validate_dllm_request = Mock(return_value=None)
        scheduler.spec_algorithm = NS(
            is_dflash_family=lambda: False, is_uno=lambda: False
        )
        scheduler.init_req_max_new_tokens = Mock()
        scheduler.max_req_input_len = 2000
        scheduler.tree_cache = NS(cache_controller=NS(pp_prefetch_command_group=None))
        scheduler.grammar_manager = NS(process_req_with_grammar=lambda req: False)
        scheduler._add_request_to_queue = Mock()
        from sglang.srt.runtime_context import get_parallel

        with get_parallel().override(pp_rank=0):
            scheduler.handle_generate_request(tokenized)
        req = scheduler._add_request_to_queue.call_args.args[0]
        self.assertIsInstance(req, Req)
        self.assertIs(
            req.flexkv_tokenizer_prefix,
            self.connector.bound[next(iter(self.connector.bound))],
        )
        self.assertFalse(self.connector.released)
        self.assertNotIn(tokenized.flexkv_tokenizer_ticket, self.inbox.pending)

    def test_hint_cleanup_survives_mm_ownership_transfer(self):
        hint = NS()
        inbox = NS(claim=Mock(return_value=hint), discard=Mock())
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.flexkv_tokenizer_inbox = inbox
        tokenized = self.tokenized(array("q", range(17)))

        def fail_after_mm_transfer(recv_req, mm_cleanup, **kwargs):
            self.assertIs(kwargs["tokenizer_hint"], hint)
            mm_cleanup.pop_all()
            raise ValueError("validation failed")

        scheduler._handle_generate_request = fail_after_mm_transfer
        with self.assertRaisesRegex(ValueError, "validation failed"):
            scheduler.handle_generate_request(tokenized)
        inbox.discard.assert_called_once_with(hint)

    def test_real_req_changed_logprob_or_attempt_rejects(self):
        for change in ("logprob", "attempt"):
            tokenized = self.tokenized(list(range(17)), rid=change)
            hint = self.receive_hint(tokenized)
            req = self.req(tokenized, array("q", tokenized.input_ids))
            if change == "logprob":
                req.return_logprob = True
                req.logprob_start_len = 8
            else:
                req.advance_cache_request_handle()
            self.assertFalse(self.inbox.adopt(hint, req))
            self.inbox.discard(hint)
        self.assertEqual(len(self.connector.released), 2)
        self.assertFalse(self.connector.bound)


if __name__ == "__main__":
    unittest.main()
