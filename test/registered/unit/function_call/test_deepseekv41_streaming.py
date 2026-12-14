"""Append-only V4.1 arguments: arbitrary chunking, JSON types and failure cases."""

import json
import random
import unittest

from sglang.srt.entrypoints.openai.protocol import Function, Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.deepseekv41_detector import DeepSeekV41Detector
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(3.0, "base-a-test-cpu")

DSML = "｜DSML｜"
OPEN = f'<{DSML} invoke name="run">'
CLOSE = f"</{DSML} invoke>"
PARAM_CLOSE = f"</{DSML} parameter>"


def param(key, value, is_string=True):
    body = (
        value if is_string else json.dumps(value, ensure_ascii=False, allow_nan=False)
    )
    return f'<{DSML} parameter name="{key}" string="{str(is_string).lower()}">{body}{PARAM_CLOSE}'


def invoke(body, name="run"):
    return f'<{DSML} invoke name="{name}">{body}{CLOSE}'


def wrapped(body):
    return f"<{DSML} calls>\n{body}\n</{DSML} calls>"


def assemble(calls):
    by_index = {}
    for c in calls:
        entry = by_index.setdefault(c.tool_index, {"names": [], "parts": []})
        if c.name:
            entry["names"].append(c.name)
        entry["parts"].append(c.parameters)
    return by_index


class TestDeepSeekV41ArgumentStreaming(CustomTestCase):
    def setUp(self):
        self.tools = [
            Tool(type="function", function=Function(name="run", parameters={}))
        ]
        self.enterContext(envs.SGLANG_TOOL_STREAM.override(True))

    def feed(self, chunks):
        detector = DeepSeekV41Detector()
        calls, normal = [], ""
        for chunk in chunks:
            result = detector.parse_streaming_increment(chunk, self.tools)
            calls.extend(result.calls)
            normal += result.normal_text
        result = detector.finish(self.tools)
        calls.extend(result.calls)
        normal += result.normal_text
        return detector, normal, calls

    def assert_round_trip(self, text, expected, sizes=(1, 2, 3, 7, 23, 10000)):
        for size in sizes:
            with self.subTest(size=size):
                d, normal, calls = self.feed(
                    text[i : i + size] for i in range(0, len(text), size)
                )
                self.assertNotIn(DSML, normal)
                assembled = assemble(calls)
                self.assertEqual(list(assembled), list(range(len(expected))))
                for index, (name, args) in enumerate(expected):
                    self.assertEqual(assembled[index]["names"], [name])
                    raw = "".join(assembled[index]["parts"])
                    self.assertEqual(json.loads(raw), args)
                    self.assertEqual(d.streamed_args_for_tool[index], raw)
                    self.assertEqual(d.prev_tool_call_arr[index]["arguments"], raw)
                self.assertEqual(d.finish(self.tools).calls, [])

    def test_string_body_streams_before_parameter_or_invoke_close(self):
        d = DeepSeekV41Detector()
        d.parse_streaming_increment(
            OPEN + f'<{DSML} parameter name="text" string="true">', self.tools
        )
        deltas = []
        for body in ("first ", 'quote " slash \\', "\n\u4e2d\u6587😀", " last"):
            r = d.parse_streaming_increment(body, self.tools)
            self.assertTrue(any(c.parameters for c in r.calls))
            deltas.extend(c.parameters for c in r.calls)
        self.assertEqual(
            json.loads('"' + "".join(deltas) + '"'),
            'first quote " slash \\\n\u4e2d\u6587😀 last',
        )
        d.parse_streaming_increment(PARAM_CLOSE + CLOSE, self.tools)
        self.assertEqual(
            json.loads(d.streamed_args_for_tool[0]),
            {"text": 'first quote " slash \\\n\u4e2d\u6587😀 last'},
        )

    def test_nested_non_string_streams_before_parameter_close(self):
        d = DeepSeekV41Detector()
        d.parse_streaming_increment(
            OPEN + f'<{DSML} parameter name="data" string="false">', self.tools
        )
        deltas = []
        for body in ('{"rows":[', '{"x":1},', '{"x":2}],', '"ok":true}'):
            r = d.parse_streaming_increment(body, self.tools)
            self.assertTrue(any(c.parameters for c in r.calls))
            deltas.extend(c.parameters for c in r.calls)
        d.parse_streaming_increment(PARAM_CLOSE + CLOSE, self.tools)
        self.assertEqual(
            json.loads(d.streamed_args_for_tool[0]),
            {"data": {"rows": [{"x": 1}, {"x": 2}], "ok": True}},
        )
        self.assertGreater(len(deltas), 1)

    def test_direct_json_streams_and_root_closer_is_held(self):
        d = DeepSeekV41Detector()
        calls = []
        for chunk in (
            OPEN,
            '{"text":"',
            "hello\\n",
            'world",',
            '"data":[1,',
            "true,null]}",
            " \n\t",
        ):
            calls.extend(d.parse_streaming_increment(chunk, self.tools).calls)
        raw = "".join(c.parameters for c in calls)
        self.assertIn("hello", raw)
        with self.assertRaises(json.JSONDecodeError):
            json.loads(raw)
        calls.extend(d.parse_streaming_increment(CLOSE, self.tools).calls)
        self.assertEqual(
            json.loads("".join(c.parameters for c in calls)),
            {"text": "hello\nworld", "data": [1, True, None]},
        )

    def test_all_json_types_and_numbers(self):
        values = [
            None,
            True,
            False,
            0,
            -17,
            1.25,
            -0.0,
            1e-120,
            1e120,
            [],
            {},
            [1, True, None, {"deep": [[], {}]}],
            {"\u4e2d\u6587": '"\\\n\u0000😀'},
        ]
        body = "\n".join(param(f"p{i}", v, False) for i, v in enumerate(values))
        self.assert_round_trip(
            wrapped(invoke(body)), [("run", {f"p{i}": v for i, v in enumerate(values)})]
        )

    def test_numbers_and_json_escapes_split_at_every_character(self):
        body = f'<{DSML} parameter name="a" string="false">-1.234e-12{PARAM_CLOSE}'
        raw = r'{"text":"backslash \\ quote \" unicode \u4e2d surrogate \ud83d\ude00","n":-1.234e+12}'
        self.assert_round_trip(
            invoke(body) + invoke(raw),
            [("run", {"a": -1.234e-12}), ("run", json.loads(raw))],
        )

    def test_string_whitespace_controls_and_markup(self):
        text = ' \n\t\r\u0000\b\f\u4e2d\u6587😀 e\u0301 " \\ <div>x</div> < / <｜DSML｜ parX </｜DSML｜ parameterX> \n '
        self.assert_round_trip(
            wrapped(invoke(param("text", text))), [("run", {"text": text})]
        )

    def test_parameter_key_escaping_and_duplicate_last_wins(self):
        body = param("a\\b", "first") + param("a\\b", {"last": [1, 2]}, False)
        self.assert_round_trip(invoke(body), [("run", {"a\\b": {"last": [1, 2]}})])

    def test_multi_tools_blocks_bare_and_empty_invokes(self):
        text = wrapped(invoke(param("a", "\u4e2d\u6587")) + f'<{DSML} invoke name="run"/>')
        text += wrapped(invoke("") + invoke(param("b", [1, 2], False)))
        self.assert_round_trip(
            text,
            [("run", {"a": "\u4e2d\u6587"}), ("run", {}), ("run", {}), ("run", {"b": [1, 2]})],
        )

    def test_every_single_cut_of_complex_invoke(self):
        args = {"text": '\u4e2d\u6587😀\n"\\<div>', "data": {"x": [1, True, None]}}
        text = wrapped(
            invoke(param("text", args["text"]) + param("data", args["data"], False))
        )
        for cut in range(len(text) + 1):
            with self.subTest(cut=cut):
                _, normal, calls = self.feed([text[:cut], "", text[cut:]])
                self.assertNotIn(DSML, normal)
                self.assertEqual(json.loads("".join(c.parameters for c in calls)), args)
                self.assertEqual([c.name for c in calls if c.name], ["run"])

    def test_seeded_random_chunking(self):
        rng = random.Random(20261128)
        args = {
            "text": ' \n\u4e2d\u6587😀 "\\<div>' * 8,
            "data": {"a": [False, None, {"b": -1.2e-12}]},
        }
        xml = invoke(param("text", args["text"]) + param("data", args["data"], False))
        text = "summary\n\n" + wrapped(
            xml + invoke(json.dumps(args, ensure_ascii=False))
        )
        for trial in range(1000):
            chunks, pos = [], 0
            while pos < len(text):
                size = rng.randint(1, 45)
                chunks.append(text[pos : pos + size])
                pos += size
            _, normal, calls = self.feed(chunks)
            self.assertEqual(normal.strip(), "summary", trial)
            by_index = assemble(calls)
            self.assertEqual(len(by_index), 2, trial)
            for item in by_index.values():
                self.assertEqual(item["names"], ["run"], trial)
                self.assertEqual(json.loads("".join(item["parts"])), args, trial)

    def test_zero_argument_and_direct_empty_object(self):
        self.assert_round_trip(
            invoke(" \n ") + invoke("{}"), [("run", {}), ("run", {})]
        )

    def test_completed_parameter_does_not_close_whole_arguments(self):
        d = DeepSeekV41Detector()
        calls = d.parse_streaming_increment(
            OPEN + param("text", "value"), self.tools
        ).calls
        with self.assertRaises(json.JSONDecodeError):
            json.loads("".join(c.parameters for c in calls))
        with self.assertRaisesRegex(ValueError, "before the invoke closed"):
            d.finish(self.tools)

    def test_all_truncations_after_invoke_header_error_without_placeholder(self):
        for body in (
            param("text", 'value "\\ \u4e2d\u6587'),
            param("data", {"x": [True, None]}, False),
            '{"text":"hello","data":[1,2]}',
        ):
            text = OPEN + body + CLOSE
            for cut in range(len(OPEN), len(text)):
                with self.subTest(body=body[:20], cut=cut):
                    d = DeepSeekV41Detector()
                    calls = d.parse_streaming_increment(text[:cut], self.tools).calls
                    with self.assertRaises(ValueError):
                        d.finish(self.tools)
                    self.assertFalse(any(c.parameters == "{}" for c in calls))
                    self.assertEqual(d.prev_tool_call_arr, [])

    def test_invalid_json_constants_and_shapes_error(self):
        for bad in (
            "NaN",
            "Infinity",
            "-Infinity",
            "[1,]",
            '{"x":}',
            '"bad\\x"',
            "tru",
            "",
            "not json",
        ):
            body = f'<{DSML} parameter name="x" string="false">{bad}{PARAM_CLOSE}'
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.feed([OPEN, body, CLOSE])
        for bad in ('{"x":NaN}', '{"x":1,}', '{"x":1} garbage', "[1,2]"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.feed([OPEN, bad, CLOSE])

    def test_unclosed_and_malformed_parameter_tags_error(self):
        for body in (
            f'<{DSML} parameter name="x">v{PARAM_CLOSE}',
            f'<{DSML} parameter name="x" string="true"/>',
            f'<{DSML} parameter name="x" string="true">v',
            param("x", "v") + "unexpected",
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.feed([OPEN, body, CLOSE])

    def test_unknown_tool_does_not_consume_a_known_call_index(self):
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(False):
            self.assert_round_trip(
                invoke(param("x", "v"), "unknown") + invoke(param("y", "ok")),
                [("run", {"y": "ok"})],
            )
        with envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True):
            self.assert_round_trip(
                invoke(param("x", "v"), "unknown"), [("unknown", {"x": "v"})]
            )

    def test_empty_function_name_errors_even_when_unknown_tools_are_forwarded(self):
        with (
            envs.SGLANG_FORWARD_UNKNOWN_TOOLS.override(True),
            self.assertRaises(ValueError),
        ):
            self.feed([invoke("", " ")])

    def test_plain_text_and_false_marker_prefix(self):
        text = "normal <tag> </tag> <｜DSX and \u4e2d\u6587\n"
        _, normal, calls = self.feed(text[i : i + 1] for i in range(len(text)))
        self.assertEqual(normal, text)
        self.assertEqual(calls, [])

    def test_rollback_preserves_legacy_argument_buffering(self):
        with envs.SGLANG_TOOL_STREAM.override(False):
            d = DeepSeekV41Detector()
            self.assertEqual(
                d.parse_streaming_increment(OPEN + param("x", "v"), self.tools).calls,
                [],
            )
            calls = d.parse_streaming_increment(CLOSE, self.tools).calls
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].name, "run")
            self.assertEqual(json.loads(calls[0].parameters), {"x": "v"})

    def test_parameter_name_with_gt_and_whitespace(self):
        self.assert_round_trip(
            invoke(param("a>b\n\u4e2d\u6587\\c", "value")), [("run", {"a>b\n\u4e2d\u6587\\c": "value"})]
        )

    def test_dsml_delimiters_inside_raw_json_strings_are_literal(self):
        value = (
            'before "\\ '
            + CLOSE
            + PARAM_CLOSE
            + f"<{DSML} parameter"
            + f"</{DSML} calls>"
            + " after"
        )
        args = {CLOSE: value, "nested": [value]}
        text = invoke(param("x", value, False)) + invoke(
            json.dumps(args, ensure_ascii=False)
        )
        self.assert_round_trip(text, [("run", {"x": value}), ("run", args)])

    def test_random_values_match_non_streaming(self):
        rng = random.Random(410041)
        alphabet = 'ab\u4e2d\u6587😀"\\\n\t\r\x00<>{}[]'

        def value(depth=0):
            kind = rng.randrange(7 if depth < 4 else 5)
            if kind == 0:
                return None
            if kind == 1:
                return rng.choice([True, False])
            if kind == 2:
                return rng.randint(-1000000, 1000000)
            if kind == 3:
                return rng.uniform(-10000, 10000)
            if kind == 4:
                return "".join(rng.choice(alphabet) for _ in range(rng.randrange(25)))
            if kind == 5:
                return [value(depth + 1) for _ in range(rng.randrange(5))]
            return {f"k{i}": value(depth + 1) for i in range(rng.randrange(5))}

        for trial in range(2000):
            args = {f"p{i}": value() for i in range(rng.randrange(1, 6))}
            body = "".join(param(k, v, isinstance(v, str)) for k, v in args.items())
            text = invoke(body) + invoke(json.dumps(args, ensure_ascii=False))
            chunks, pos = [], 0
            while pos < len(text):
                size = rng.randint(1, 35)
                chunks.append(text[pos : pos + size])
                pos += size
            _, _, calls = self.feed(chunks)
            by_index = assemble(calls)
            self.assertEqual(len(by_index), 2, trial)
            for item in by_index.values():
                self.assertEqual(json.loads("".join(item["parts"])), args, trial)
            nonstream = DeepSeekV41Detector().detect_and_parse(text, self.tools)
            self.assertEqual(
                [json.loads(c.parameters) for c in nonstream.calls], [args, args], trial
            )

    def test_reserved_close_inside_string_errors_instead_of_corrupt_success(self):
        # DSML has no escape for its reserved exact delimiter. Never guess a
        # repair when a literal value collides with it (legacy also rejects).
        with self.assertRaises(ValueError):
            self.feed([invoke(param("x", "a" + PARAM_CLOSE + "b"))])

    def test_direct_root_closer_is_held_across_each_invoke_close_character(self):
        for args in ({}, {"x": [1, {"s": '} \\"'}]}, {"x": "spaces   "}):
            for width in (1, 2, 3, 7):
                with self.subTest(args=args, width=width):
                    d = DeepSeekV41Detector()
                    calls = d.parse_streaming_increment(
                        OPEN + json.dumps(args), self.tools
                    ).calls
                    for pos in range(0, len(CLOSE), width):
                        calls.extend(
                            d.parse_streaming_increment(
                                CLOSE[pos : pos + width], self.tools
                            ).calls
                        )
                        raw = "".join(c.parameters for c in calls)
                        if pos + width < len(CLOSE):
                            with self.assertRaises(json.JSONDecodeError):
                                json.loads(raw)
                            self.assertEqual(d.prev_tool_call_arr, [])
                        else:
                            self.assertEqual(json.loads(raw), args)
                    self.assertEqual(len(d.prev_tool_call_arr), 1)

    def test_every_direct_json_truncation_has_no_executable_object(self):
        text = OPEN + '{"x":[1,{"s":"quote\\" and brace }"}]}' + CLOSE
        for cut in range(len(OPEN), len(text)):
            with self.subTest(cut=cut):
                d = DeepSeekV41Detector()
                calls = d.parse_streaming_increment(text[:cut], self.tools).calls
                with self.assertRaises(json.JSONDecodeError):
                    json.loads("".join(c.parameters for c in calls))
                with self.assertRaises(ValueError):
                    d.finish(self.tools)
                self.assertEqual(d.prev_tool_call_arr, [])

    def test_whitespace_body_chunks_are_streamed_in_all_string_encodings(self):
        for mode in ("string", "json", "direct"):
            with self.subTest(mode=mode):
                d = DeepSeekV41Detector()
                if mode == "direct":
                    head = OPEN + '{"text":"'
                    tail = '"}' + CLOSE
                else:
                    flag = "true" if mode == "string" else "false"
                    head = OPEN + f'<{DSML} parameter name="text" string="{flag}">'
                    if mode == "json":
                        head += '"'
                    tail = ('"' if mode == "json" else "") + PARAM_CLOSE + CLOSE
                calls = d.parse_streaming_increment(head, self.tools).calls
                for _ in range(64):
                    result = d.parse_streaming_increment(" " * 32, self.tools)
                    self.assertEqual(
                        "".join(c.parameters for c in result.calls), " " * 32
                    )
                    self.assertLessEqual(len(d._buffer), len(PARAM_CLOSE))
                    calls.extend(result.calls)
                calls.extend(d.parse_streaming_increment(tail, self.tools).calls)
                self.assertEqual(
                    json.loads("".join(c.parameters for c in calls)),
                    {"text": " " * 2048},
                )

    def test_non_string_json_formatting_whitespace_is_not_buffered(self):
        d = DeepSeekV41Detector()
        head = OPEN + f'<{DSML} parameter name="data" string="false">['
        calls = d.parse_streaming_increment(head, self.tools).calls
        for _ in range(32):
            result = d.parse_streaming_increment(" " * 64, self.tools)
            self.assertEqual("".join(c.parameters for c in result.calls), " " * 64)
            calls.extend(result.calls)
        calls.extend(
            d.parse_streaming_increment("1,2]" + PARAM_CLOSE + CLOSE, self.tools).calls
        )
        self.assertEqual(
            json.loads("".join(c.parameters for c in calls)), {"data": [1, 2]}
        )

    def test_direct_closer_and_trailing_whitespace_remain_held_for_split_close(self):
        d = DeepSeekV41Detector()
        calls = d.parse_streaming_increment(OPEN + '{"x":1} \n\t', self.tools).calls
        for char in CLOSE[:-1]:
            calls.extend(d.parse_streaming_increment(char, self.tools).calls)
            with self.assertRaises(json.JSONDecodeError):
                json.loads("".join(c.parameters for c in calls))
        calls.extend(d.parse_streaming_increment(CLOSE[-1], self.tools).calls)
        self.assertEqual(json.loads("".join(c.parameters for c in calls)), {"x": 1})

    def test_invalid_trailing_json_never_releases_a_valid_root_object(self):
        d = DeepSeekV41Detector()
        calls = d.parse_streaming_increment(OPEN + '{"x":1}', self.tools).calls
        calls.extend(d.parse_streaming_increment("X", self.tools).calls)
        with self.assertRaises(json.JSONDecodeError):
            json.loads("".join(c.parameters for c in calls))
        with self.assertRaises(ValueError):
            d.parse_streaming_increment(CLOSE, self.tools)
        self.assertEqual(d.prev_tool_call_arr, [])

    def test_raw_json_escape_parity_and_reserved_tags_at_all_chunk_sizes(self):
        for slash_count in range(10):
            value = "\\" * slash_count + '"' + CLOSE + PARAM_CLOSE + " }{ [] "
            args = {"text": value, "nested": [{"text": value}]}
            self.assert_round_trip(
                invoke(json.dumps(args, ensure_ascii=False)),
                [("run", args)],
                sizes=(1, 2, 3, 7, 19, 10000),
            )

    def test_many_tools_share_input_chunk_without_index_or_name_reuse(self):
        expected = [("run", {"x": f"value-{i}"}) for i in range(64)]
        text = wrapped("".join(invoke(param("x", args["x"])) for _, args in expected))
        self.assert_round_trip(text, expected, sizes=(1, 7, len(text)))

    def test_deep_json_failure_is_explicit_not_a_completed_tool(self):
        # Python JSON's nesting guard is an error, not a repaired tool call.
        d = DeepSeekV41Detector()
        body = '{"x":' + "[" * 20000 + "0" + "]" * 20000 + "}"
        with self.assertRaises(ValueError):
            d.parse_streaming_increment(OPEN + body + CLOSE, self.tools)
        self.assertEqual(d.prev_tool_call_arr, [])
        with self.assertRaises(ValueError):
            d.finish(self.tools)

    def test_random_direct_json_has_no_complete_nonterminal_prefix(self):
        rng = random.Random(411411)
        alphabet = '\u4e2d\u6587😀 abc"\\ {}[]<>\n\t'
        for trial in range(500):
            value = "".join(rng.choice(alphabet) for _ in range(rng.randrange(100)))
            if trial % 3 == 0:
                value += CLOSE + PARAM_CLOSE
            args = {"text": value, "nested": [trial, True, None, {"k": "}" + value}]}
            if trial % 11 == 0:
                args = {}
            text = OPEN + json.dumps(args, ensure_ascii=bool(trial % 2)) + CLOSE
            d = DeepSeekV41Detector()
            raw, position = "", 0
            while position < len(text):
                size = rng.randint(1, 31)
                result = d.parse_streaming_increment(
                    text[position : position + size], self.tools
                )
                position += size
                raw += "".join(c.parameters for c in result.calls)
                if position < len(text):
                    with self.assertRaises(json.JSONDecodeError):
                        json.loads(raw)
                    self.assertEqual(d.prev_tool_call_arr, [], trial)
                else:
                    self.assertEqual(json.loads(raw), args, trial)
            self.assertEqual(len(d.prev_tool_call_arr), 1, trial)

    def test_long_nested_raw_json_streams_each_body_chunk(self):
        value = [
            {"text": " " * 32 + f"row-{i}", "flags": [True, None], "n": i}
            for i in range(256)
        ]
        body = json.dumps(value)
        d = DeepSeekV41Detector()
        head = OPEN + f'<{DSML} parameter name="data" string="false">'
        calls = d.parse_streaming_increment(head, self.tools).calls
        emitted = 0
        for position in range(0, len(body), 128):
            result = d.parse_streaming_increment(
                body[position : position + 128], self.tools
            )
            self.assertTrue(any(c.parameters for c in result.calls))
            self.assertEqual(d._buffer, "")
            emitted += 1
            calls.extend(result.calls)
        self.assertGreater(emitted, 100)
        calls.extend(d.parse_streaming_increment(PARAM_CLOSE + CLOSE, self.tools).calls)
        self.assertEqual(
            json.loads("".join(c.parameters for c in calls)), {"data": value}
        )

    def test_unfinished_invoke_header_is_an_explicit_error(self):
        for header in (
            f"<{DSML} inv",
            f"<{DSML} invoke",
            f'<{DSML} invoke name="',
            f'<{DSML} invoke name="run"',
            f'<{DSML} invoke name="run"/',
        ):
            for size in (1, 7, 1000):
                with self.subTest(header=header, size=size):
                    text = f"<{DSML} calls>\n" + header
                    d = DeepSeekV41Detector()
                    calls = []
                    for pos in range(0, len(text), size):
                        calls.extend(
                            d.parse_streaming_increment(
                                text[pos : pos + size], self.tools
                            ).calls
                        )
                    self.assertEqual(calls, [])
                    with self.assertRaises(ValueError):
                        d.finish(self.tools)

    def test_unmatched_raw_value_closer_errors_before_emitting_outer_root(self):
        for value in ("1}", "false}", "null}", '"value"}', "[1,2]}", "{} }"):
            with self.subTest(value=value):
                d = DeepSeekV41Detector()
                head = OPEN + f'<{DSML} parameter name="x" string="false">'
                d.parse_streaming_increment(head, self.tools)
                with self.assertRaises(ValueError):
                    d.parse_streaming_increment(value, self.tools)
                self.assertEqual(d.prev_tool_call_arr, [])

    def test_non_streaming_is_unchanged(self):
        text = invoke(param("text", ' \n"\\\u4e2d\u6587 ') + param("data", [1, None], False))
        d = DeepSeekV41Detector()
        result = d.detect_and_parse(text, self.tools)
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(
            json.loads(result.calls[0].parameters),
            {"text": ' \n"\\\u4e2d\u6587 ', "data": [1, None]},
        )


if __name__ == "__main__":
    unittest.main()
