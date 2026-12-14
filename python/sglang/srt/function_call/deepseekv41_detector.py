import json
import re

from sglang.srt.entrypoints.openai.protocol import Tool
from sglang.srt.environ import envs
from sglang.srt.function_call.core_types import StreamingParseResult, ToolCallItem
from sglang.srt.function_call.deepseekv32_detector import (
    DeepSeekV32Detector,
    _reject_json_constant,
)


class DeepSeekV41Detector(DeepSeekV32Detector):
    """DeepSeek V4.1 DSML detector.

    The leading space in each tag name below is intentional, not a typo.

    Streaming emits append-only JSON fragments, including non-string values.
    As with vLLM's DSML string extender (#58780), string body fragments are
    escaped independently and a possible split delimiter is held back. Unlike
    partial-json reserialization, this never guesses a closing quote/bracket or
    rewrites an already-streamed number, escape, or duplicate key.

    Only a validated, closed invoke receives its final object closer. Malformed
    or truncated invokes raise ValueError (the serving layer emits an SSE error),
    NOT a synthetic executable {}. Clients must wait for successful completion
    before executing any streamed tool call. Non-streaming remains inherited.
    """

    tool_calls_block_name = " calls"
    invoke_tag_name = " invoke"
    parameter_tag_name = " parameter"
    strip_string_param_value: bool = False

    tool_calls_prefix = "\n\n"
    think_end_token = "</think>"

    def __init__(self):
        super().__init__()
        self.stream_arguments = envs.SGLANG_TOOL_STREAM.get()
        self._state = "outside"
        self._saw_dsml = False
        self._parts: list[str] = []
        self._value_parts: list[str] = []
        self._param_count = 0
        self._function_name = ""
        self._skip_tool = False
        self._json_in_string = False
        self._json_escape = False
        self._json_depth = 0
        self._dsml_open = f"<{self.dsml_token}"
        self._dsml_close = f"</{self.dsml_token}"
        parameter = f"{self.dsml_token}{self.parameter_tag_name}"
        self._param_start = f"<{parameter}"
        self._param_end = f"</{parameter}>"
        self._invoke_head = re.compile(
            rf'{re.escape(self.invoke_start_token)}\s+name="([^"]+)"\s*(/?)>'
        )
        self._param_head = re.compile(
            rf'{re.escape(self._param_start)}\s+name="([^"]+)"'
            r'\s+string="([^"]+)"\s*>'
        )

    def _scan_json_state(self, text: str, *, stop_at_root: bool = False):
        quoted, escaped, depth = (
            self._json_in_string,
            self._json_escape,
            self._json_depth,
        )
        root_end = None
        for index, char in enumerate(text):
            if escaped:
                escaped = False
            elif quoted and char == "\\":
                escaped = True
            elif char == '"':
                quoted = not quoted
            elif not quoted:
                if char in "{[":
                    depth += 1
                elif char in "}]":
                    if depth == 0:
                        raise ValueError(
                            "Unexpected closing delimiter in DeepSeek JSON"
                        )
                    depth -= 1
                    if char == "}" and depth == 0 and root_end is None:
                        root_end = index
                        if stop_at_root:
                            break
        return quoted, escaped, depth, root_end

    def _track_json_string(self, text: str) -> None:
        # A DSML-looking delimiter inside a raw JSON string is data, not markup.
        self._json_in_string, self._json_escape, self._json_depth, _ = (
            self._scan_json_state(text)
        )

    def _tag_end(self) -> int:
        # A > inside a quoted parameter/tool name is not the end of its tag.
        quoted = False
        for index, char in enumerate(self._buffer):
            if char == '"':
                quoted = not quoted
            elif char == ">" and not quoted:
                return index
        return -1

    def _take_until(self, tokens: list[str], *, hold_root: bool = False):
        """Consume safe text, retaining any suffix that could become a tag.

        Direct JSON retains its root } until a complete invoke closer arrives.
        JSON depth/quotes distinguish that } from nested objects/string data.
        Do not hold ordinary values or whitespace, and do not let a partial
        DSML closer push the root } into an unvalidated argument delta.
        """
        positions = [(self._buffer.find(t), t) for t in tokens]
        found = [(i, t) for i, t in positions if i >= 0]
        if found:
            end, token = min(found)
        else:
            end, token = len(self._buffer), None
            for t in tokens:
                for size in range(1, min(len(t), len(self._buffer) + 1)):
                    if self._buffer.endswith(t[:size]):
                        end = min(end, len(self._buffer) - size)
        if hold_root:
            quoted, _, _, root_end = self._scan_json_state(
                self._buffer[:end], stop_at_root=token is None
            )
            if root_end is not None:
                if token is None:
                    end = root_end
                elif token != self.invoke_end_token or quoted:
                    raise ValueError("Trailing data in DeepSeek V4.1 JSON invoke")
        text, self._buffer = self._buffer[:end], self._buffer[end:]
        return text, token

    def _emit(self, calls: list[ToolCallItem], text: str) -> None:
        if not text:
            return
        self._parts.append(text)
        if not self._skip_tool:
            # One SSE tool delta per tool per input chunk, not per parser state.
            if calls and calls[-1].tool_index == self.current_tool_id:
                calls[-1].parameters += text
                return
            calls.append(
                ToolCallItem(
                    tool_index=self.current_tool_id, name=None, parameters=text
                )
            )

    def _complete(self, calls: list[ToolCallItem], tail: str) -> None:
        arguments = "".join(self._parts) + tail
        try:
            parsed = json.loads(arguments, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError) as exc:
            # Do not include model-generated parameter values in error messages.
            raise ValueError("Invalid DeepSeek V4.1 streamed tool arguments") from exc
        if not isinstance(parsed, dict):
            # ValueError is the serving layer's SSE-error contract.
            raise ValueError("DeepSeek V4.1 tool arguments must be a JSON object")  # noqa: TRY004
        self._emit(calls, tail)
        if not self._skip_tool:
            self.prev_tool_call_arr.append(
                {"name": self._function_name, "arguments": arguments}
            )
            self.streamed_args_for_tool.append(arguments)
            self.current_tool_id += 1
        self._parts = []
        self._state = "outside"

    def parse_streaming_increment(
        self, new_text: str, tools: list[Tool]
    ) -> StreamingParseResult:
        if not self.stream_arguments:
            return super().parse_streaming_increment(new_text, tools)
        self._buffer += new_text
        calls: list[ToolCallItem] = []
        normal: list[str] = []
        while self._buffer:
            if self._state == "outside":
                text, marker = self._take_until([self._dsml_open, self._dsml_close])
                # Match the legacy detector: prose after a DSML block is withheld.
                if not self._saw_dsml:
                    if marker:
                        normal.append(text.removesuffix("\n\n"))
                    else:
                        stripped = text.rstrip()
                        normal.append(stripped)
                        self._buffer = text[len(stripped) :] + self._buffer
                if marker is None:
                    break
                self._saw_dsml = True
                end = self._tag_end()
                if end < 0:
                    break
                tag, self._buffer = self._buffer[: end + 1], self._buffer[end + 1 :]
                if tag in (self.bot_token, self.eot_token):
                    continue
                match = self._invoke_head.fullmatch(tag)
                if not match:
                    raise ValueError("Malformed DeepSeek V4.1 invoke tag")
                self._function_name = match[1].strip()
                if not self._function_name:
                    raise ValueError("Empty DeepSeek V4.1 function name")
                self._skip_tool = (
                    self._function_name not in self._get_tool_indices(tools)
                    and not envs.SGLANG_FORWARD_UNKNOWN_TOOLS.get()
                )
                self.current_tool_id = max(0, self.current_tool_id)
                self._parts = []
                self._param_count = 0
                if not self._skip_tool:
                    calls.append(
                        ToolCallItem(
                            tool_index=self.current_tool_id,
                            name=self._function_name,
                            parameters="",
                        )
                    )
                if match[2]:
                    self._complete(calls, "{}")
                else:
                    self._state = "body"
            elif self._state in ("body", "xml"):
                self._buffer = self._buffer.lstrip()
                if not self._buffer:
                    break
                if self._state == "body" and self._buffer.startswith("{"):
                    self._state = "direct"
                    self._json_in_string = self._json_escape = False
                    self._json_depth = 0
                    continue
                if self._buffer.startswith(self.invoke_end_token):
                    self._buffer = self._buffer[len(self.invoke_end_token) :]
                    self._complete(calls, "}" if self._param_count else "{}")
                    continue
                if any(
                    token.startswith(self._buffer)
                    for token in (self.invoke_end_token, self._param_start)
                ):
                    break
                end = self._tag_end()
                if end < 0 and self._buffer.startswith(self._param_start):
                    break
                match = self._param_head.fullmatch(self._buffer[: end + 1])
                if not match:
                    raise ValueError("Malformed DeepSeek V4.1 parameter tag")
                self._buffer = self._buffer[end + 1 :]
                prefix = "{" if not self._param_count else ", "
                self._emit(
                    calls, prefix + json.dumps(match[1], ensure_ascii=False) + ": "
                )
                self._param_count += 1
                self._value_parts = []
                self._state = "string" if match[2] == "true" else "json"
                self._json_in_string = self._json_escape = False
                self._json_depth = 0
                if self._state == "string":
                    self._emit(calls, '"')
            else:
                direct = self._state == "direct"
                expected = self.invoke_end_token if direct else self._param_end
                text, token = self._take_until(
                    [
                        expected,
                        self.invoke_end_token,
                        self._param_start,
                        self.eot_token,
                    ],
                    hold_root=direct,
                )
                if self._state != "string":
                    self._track_json_string(text)
                    if token and self._json_in_string:
                        # Consume the literal delimiter, without closing anything.
                        self._buffer = self._buffer[len(token) :]
                        text += token
                        self._emit(calls, text)
                        if not direct:
                            self._value_parts.append(text)
                        continue
                if direct and token:
                    if token != expected:
                        raise ValueError("Malformed DeepSeek V4.1 direct JSON invoke")
                    self._complete(calls, text)
                else:
                    self._emit(
                        calls,
                        json.dumps(text, ensure_ascii=False)[1:-1]
                        if self._state == "string"
                        else text,
                    )
                    if self._state == "json":
                        self._value_parts.append(text)
                    if token is None:
                        break
                    if token != expected:
                        raise ValueError("Unclosed DeepSeek V4.1 parameter")
                    if self._state == "string":
                        self._emit(calls, '"')
                    else:
                        try:
                            json.loads(
                                "".join(self._value_parts),
                                parse_constant=_reject_json_constant,
                            )
                        except (ValueError, RecursionError) as exc:
                            raise ValueError(
                                "Invalid DeepSeek V4.1 non-string parameter"
                            ) from exc
                    self._value_parts = []
                    self._state = "xml"
                self._buffer = self._buffer[len(expected) :]
        return StreamingParseResult(normal_text="".join(normal), calls=calls)

    def finish(self, tools: list[Tool]) -> StreamingParseResult:
        if not self.stream_arguments:
            return super().finish(tools)
        pending = self._buffer.lstrip()
        unclosed_header = pending.startswith(self.invoke_start_token) or (
            len(pending) > len(self._dsml_open) + 1
            and self.invoke_start_token.startswith(pending)
        )
        if self._state != "outside" or unclosed_header:
            raise ValueError("DeepSeek V4.1 stream ended before the invoke closed")
        buffered, self._buffer = self._buffer, ""
        return StreamingParseResult(
            normal_text="" if self._saw_dsml else self._text_before_dsml(buffered)
        )

    def get_structural_tag_name(self) -> str | None:
        return "deepseek_v4_1"
