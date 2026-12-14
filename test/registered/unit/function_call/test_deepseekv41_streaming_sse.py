"""Exercise real chat SSE generation with a synthetic tokenizer event source."""

import json
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest, Function, Tool
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(2.0, "base-a-test-cpu")

DSML = "｜DSML｜"
OPEN = f'<{DSML} invoke name="run">'
CLOSE = f"</{DSML} invoke>"


class TestDeepSeekV41SSEIntegrity(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(envs.SGLANG_TOOL_STREAM.override(True))

    async def collect(
        self,
        text,
        size=7,
        finish="stop",
        incremental=True,
        tool_choice="auto",
        abort_error=False,
        reasoning=False,
        interleave=False,
    ):
        events = []
        if isinstance(text, dict):
            texts = text
        else:
            texts = {0: text}
        for index, value in texts.items():
            parts = [value[p : p + size] for p in range(0, len(value), size)] or [""]
            seen = ""
            for position, part in enumerate(parts):
                seen += part
                meta = {
                    "id": "local-stream-review",
                    "prompt_tokens": 10,
                    "completion_tokens": len(seen),
                }
                reason = finish.get(index) if isinstance(finish, dict) else finish
                if position == len(parts) - 1 and reason is not None:
                    meta["finish_reason"] = {"type": reason}
                    if abort_error:
                        meta["finish_reason"].update(
                            status_code=HTTPStatus.REQUEST_TIMEOUT,
                            message="fixture timeout",
                        )
                events.append(
                    {
                        "text": part if incremental else seen,
                        "index": index,
                        "meta_info": meta,
                    }
                )

        if interleave:
            events.sort(
                key=lambda event: (
                    event["meta_info"]["completion_tokens"],
                    event["index"],
                )
            )

        async def generate_request(_adapted, _raw):
            for event in events:
                yield event

        server = object.__new__(OpenAIServingChat)
        server.tool_call_parser = "deepseekv41"
        server.reasoning_parser = "deepseek-v41" if reasoning else None
        server.template_manager = SimpleNamespace(force_reasoning=False)
        server._get_reasoning_from_request = lambda req: False
        server.tokenizer_manager = SimpleNamespace(
            tokenizer=None, generate_request=generate_request
        )
        server._effective_tools = lambda req: req.tools
        server._reported_prompt_tokens = lambda meta: meta["prompt_tokens"]
        server._should_return_input_ids = lambda req: False
        server._should_return_output_ids = lambda req: False
        server._get_history_tool_calls_cnt = lambda req: 0
        request = ChatCompletionRequest(
            model="fixture",
            messages=[{"role": "user", "content": "test"}],
            stream=True,
            tools=[Tool(type="function", function=Function(name="run", parameters={}))],
            tool_choice=tool_choice,
            stream_options=None,
            logprobs=False,
            separate_reasoning=reasoning,
            stream_reasoning=True,
            continue_final_message=False,
            chat_template_kwargs=None,
            return_spec_tokens_details=False,
            return_hidden_states=False,
            return_routed_experts=False,
            return_cached_tokens_details=False,
            n=len(texts),
        )
        config = SimpleNamespace(
            incremental_streaming_output=incremental,
            stream_response_default_include_usage=False,
        )
        with patch(
            "sglang.srt.entrypoints.openai.serving_chat.get_serving",
            return_value=config,
        ):
            raw = [
                chunk
                async for chunk in server._generate_chat_stream(None, request, None)
            ]
        self.assertEqual(raw[-1], "data: [DONE]\n\n")
        return [json.loads(chunk[len("data: ") :]) for chunk in raw[:-1]]

    @staticmethod
    def tool_items(chunks):
        calls = {}
        for chunk in chunks:
            for choice in chunk.get("choices", []):
                for call in choice["delta"].get("tool_calls") or []:
                    key = (choice["index"], call["index"])
                    item = calls.setdefault(
                        key, {"ids": [], "names": [], "arguments": ""}
                    )
                    if call.get("id"):
                        item["ids"].append(call["id"])
                    function = call["function"]
                    if function.get("name"):
                        item["names"].append(function["name"])
                    item["arguments"] += function.get("arguments") or ""
        return calls

    @staticmethod
    def finish_reasons(chunks):
        return [
            choice["finish_reason"]
            for chunk in chunks
            for choice in chunk.get("choices", [])
            if choice.get("finish_reason")
        ]

    async def test_valid_calls_finish_with_tool_calls_and_valid_json(self):
        args = {"text": '\u4e2d\u6587 "\\\n' + " " * 128, "nested": [1, True, None, {"x": "}"}]}
        text = OPEN + json.dumps(args, ensure_ascii=False) + CLOSE
        for incremental in (False, True):
            for size in (1, 7, 64, len(text)):
                with self.subTest(incremental=incremental, size=size):
                    chunks = await self.collect(
                        text, size=size, incremental=incremental
                    )
                    self.assertFalse(any("error" in c for c in chunks))
                    self.assertEqual(self.finish_reasons(chunks), ["tool_calls"])
                    item = self.tool_items(chunks)[(0, 0)]
                    self.assertEqual(item["names"], ["run"])
                    self.assertEqual(len(item["ids"]), 1)
                    self.assertEqual(json.loads(item["arguments"]), args)

    async def test_truncation_stop_and_length_emit_error_not_success(self):
        text = OPEN + '{"x":[1,{"text":"value"}]}' + CLOSE
        for reason in ("stop", "length"):
            for cut in range(len(OPEN), len(text)):
                with self.subTest(reason=reason, cut=cut):
                    chunks = await self.collect(text[:cut], finish=reason)
                    self.assertEqual(len([c for c in chunks if "error" in c]), 1)
                    self.assertEqual(self.finish_reasons(chunks), [])
                    for item in self.tool_items(chunks).values():
                        with self.assertRaises(json.JSONDecodeError):
                            json.loads(item["arguments"])

    async def test_invalid_json_emits_error_and_no_finish_reason(self):
        for body in ('{"x":NaN}', '{"x":1}X', '{"x":[1,]}'):
            chunks = await self.collect(OPEN + body + CLOSE)
            self.assertEqual(len([c for c in chunks if "error" in c]), 1)
            self.assertEqual(self.finish_reasons(chunks), [])

    async def test_backend_eof_without_finish_reason_is_an_error(self):
        for text in (OPEN + '{"x":1}', OPEN + '{"x":1}' + CLOSE):
            chunks = await self.collect(text, finish=None)
            self.assertEqual(len([c for c in chunks if "error" in c]), 1)
            self.assertEqual(self.finish_reasons(chunks), [])

    async def test_graceful_abort_leaves_incomplete_json_and_abort_reason(self):
        chunks = await self.collect(OPEN + '{"x":1}' + CLOSE[:5], finish="abort")
        self.assertEqual(self.finish_reasons(chunks), ["abort"])
        self.assertFalse(any("error" in c for c in chunks))
        with self.assertRaises(json.JSONDecodeError):
            json.loads(self.tool_items(chunks)[(0, 0)]["arguments"])

    async def test_system_abort_emits_error_without_success(self):
        chunks = await self.collect(OPEN + '{"x":1}', finish="abort", abort_error=True)
        self.assertEqual(len([c for c in chunks if "error" in c]), 1)
        self.assertEqual(self.finish_reasons(chunks), [])

    async def test_two_choices_have_distinct_ids_and_correct_arguments(self):
        texts = {i: OPEN + json.dumps({"x": i}) + CLOSE for i in range(2)}
        chunks = await self.collect(texts)
        calls = self.tool_items(chunks)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({item["ids"][0] for item in calls.values()}), 2)
        for (index, tool_index), item in calls.items():
            self.assertEqual(tool_index, 0)
            self.assertEqual(json.loads(item["arguments"]), {"x": index})
            self.assertEqual(len(item["ids"]), 1)
        self.assertEqual(self.finish_reasons(chunks), ["tool_calls", "tool_calls"])

    async def test_required_choice_uses_native_streaming_parser(self):
        chunks = await self.collect(OPEN + '{"x":1}' + CLOSE, tool_choice="required")
        self.assertEqual(self.finish_reasons(chunks), ["tool_calls"])
        self.assertEqual(
            json.loads(self.tool_items(chunks)[(0, 0)]["arguments"]), {"x": 1}
        )

    async def test_later_tool_error_does_not_emit_success_for_previous_tool(self):
        text = OPEN + '{"x":1}' + CLOSE + OPEN + '{"y":NaN}' + CLOSE
        chunks = await self.collect(text, size=1)
        self.assertEqual(len([c for c in chunks if "error" in c]), 1)
        self.assertEqual(self.finish_reasons(chunks), [])
        self.assertEqual(
            json.loads(self.tool_items(chunks)[(0, 0)]["arguments"]), {"x": 1}
        )

    async def test_complete_call_at_length_limit_keeps_length_reason(self):
        chunks = await self.collect(OPEN + '{"x":1}' + CLOSE, finish="length")
        self.assertFalse(any("error" in c for c in chunks))
        self.assertEqual(self.finish_reasons(chunks), ["length"])
        self.assertEqual(
            json.loads(self.tool_items(chunks)[(0, 0)]["arguments"]), {"x": 1}
        )

    async def test_eof_in_second_choice_is_not_hidden_by_first_choice_completion(self):
        texts = {0: OPEN + '{"x":0}' + CLOSE, 1: OPEN + '{"x":1}' + CLOSE[:4]}
        chunks = await self.collect(texts, finish={0: "stop", 1: None})
        self.assertEqual(len([c for c in chunks if "error" in c]), 1)
        self.assertEqual(self.finish_reasons(chunks), [])

    async def test_reasoning_and_tool_streams_do_not_mix(self):
        text = "<think>\u5206\u6790\u4e00\u4e0b。</think>\n\n" + OPEN + '{"x":1}' + CLOSE
        for incremental in (False, True):
            for size in (1, 7, 64):
                with self.subTest(incremental=incremental, size=size):
                    chunks = await self.collect(
                        text, size=size, incremental=incremental, reasoning=True
                    )
                    self.assertFalse(any("error" in c for c in chunks))
                    reasoning = "".join(
                        choice["delta"].get("reasoning_content", "") or ""
                        for chunk in chunks
                        for choice in chunk.get("choices", [])
                    )
                    self.assertEqual(reasoning, "\u5206\u6790\u4e00\u4e0b。")
                    self.assertEqual(self.finish_reasons(chunks), ["tool_calls"])
                    self.assertEqual(
                        json.loads(self.tool_items(chunks)[(0, 0)]["arguments"]),
                        {"x": 1},
                    )

    async def test_interleaved_choices_do_not_share_parser_state(self):
        args = {0: {"text": " " * 64 + "long", "x": 0}, 1: {"text": "short", "x": 1}}
        texts = {i: OPEN + json.dumps(value) + CLOSE for i, value in args.items()}
        for incremental in (False, True):
            chunks = await self.collect(texts, incremental=incremental, interleave=True)
            self.assertFalse(any("error" in c for c in chunks))
            calls = self.tool_items(chunks)
            self.assertEqual(len(calls), 2)
            self.assertEqual(len({item["ids"][0] for item in calls.values()}), 2)
            for (index, _), item in calls.items():
                self.assertEqual(json.loads(item["arguments"]), args[index])
                self.assertEqual(item["names"], ["run"])
                self.assertEqual(len(item["ids"]), 1)
            self.assertEqual(self.finish_reasons(chunks), ["tool_calls", "tool_calls"])

    async def test_unfinished_invoke_header_is_not_a_successful_empty_response(self):
        for header in (
            f"<{DSML} inv",
            f"<{DSML} invoke",
            f'<{DSML} invoke name="',
            f'<{DSML} invoke name="run"',
            f'<{DSML} invoke name="run"/',
        ):
            for choice in ("auto", "required"):
                for reason in ("stop", "length", None):
                    with self.subTest(header=header, choice=choice, reason=reason):
                        chunks = await self.collect(
                            f"<{DSML} calls>\n" + header,
                            finish=reason,
                            tool_choice=choice,
                        )
                        self.assertEqual(len([c for c in chunks if "error" in c]), 1)
                        self.assertEqual(self.finish_reasons(chunks), [])
                        self.assertEqual(self.tool_items(chunks), {})

    async def test_malformed_raw_parameter_cannot_close_outer_arguments(self):
        head = OPEN + f'<{DSML} parameter name="x" string="false">'
        for value in ("1}", "false}", "null}", '"value"}', "[1,2]}", "{} }"):
            with self.subTest(value=value):
                chunks = await self.collect(head + value, size=1, finish=None)
                self.assertEqual(len([c for c in chunks if "error" in c]), 1)
                self.assertEqual(self.finish_reasons(chunks), [])
                for item in self.tool_items(chunks).values():
                    with self.assertRaises(json.JSONDecodeError):
                        json.loads(item["arguments"])

    async def test_tool_choice_none_bypasses_tool_parser(self):
        text = OPEN + '{"x":1}' + CLOSE
        chunks = await self.collect(text, tool_choice="none")
        self.assertEqual(self.tool_items(chunks), {})
        self.assertEqual(
            "".join(
                c["delta"].get("content", "") or ""
                for chunk in chunks
                for c in chunk.get("choices", [])
            ),
            text,
        )
        self.assertEqual(self.finish_reasons(chunks), ["stop"])


if __name__ == "__main__":
    unittest.main()
