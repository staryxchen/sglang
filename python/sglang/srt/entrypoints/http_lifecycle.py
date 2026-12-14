"""Request-scoped, server-side ASGI response timing. Never inspect body contents."""

from __future__ import annotations

import asyncio
import os
from time import perf_counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from starlette.requests import Request

_SCOPE_KEY = "sglang.http_lifecycle"
_GENERATION_PATHS = frozenset(
    {
        "/generate",
        "/v1/completions",
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/audio/transcriptions",
        "/v1/systemone",
        "/invocations",
        os.environ.get("SGLANG_OLLAMA_CHAT_ROUTE", "/api/chat"),
        os.environ.get("SGLANG_OLLAMA_GENERATE_ROUTE", "/api/generate"),
        os.environ.get("AIP_PREDICT_ROUTE", "/vertex_generate"),
    }
)


class _HttpTiming:
    def __init__(self):
        self.started = perf_counter()
        # True once this rid passed the existing request.finished slow-log filter.
        self.rids: dict[str, bool] = {}
        self.first_handoff = None
        self.first_body_start = None
        self.last_body_end = None
        self.terminal_body_end = None
        self.attempts = 0
        self.nonempty_bodies = 0
        self.total_wait = 0.0
        self.max_wait = 0.0
        self.outcome = "incomplete"

    def mark_handoff(self):
        if self.first_handoff is None:
            self.first_handoff = perf_counter()

    def summary(self):
        data = {
            "outcome": self.outcome,
            "body_send_attempts": self.attempts,
            "nonempty_body_sends": self.nonempty_bodies,
            "body_send_wait_total_ms": self.total_wait * 1000,
            "body_send_wait_max_ms": self.max_wait * 1000,
        }
        if self.first_body_start is not None:
            data["first_body_send_start_ms"] = (
                self.first_body_start - self.started
            ) * 1000
            data["last_body_send_end_ms"] = (self.last_body_end - self.started) * 1000
            # Batched rids share a response; adapters can send a preamble before
            # the first tokenizer handoff. Neither has a per-rid first body gap.
            if (
                len(self.rids) == 1
                and self.first_handoff is not None
                and self.first_handoff <= self.first_body_start
            ):
                data["first_handoff_to_first_body_ms"] = (
                    self.first_body_start - self.first_handoff
                ) * 1000
        if self.terminal_body_end is not None:
            data["terminal_body_send_end_ms"] = (
                self.terminal_body_end - self.started
            ) * 1000
        return data


def register_http_lifecycle(request: Request | None, rid: str) -> _HttpTiming | None:
    if request is not None and (timing := request.scope.get(_SCOPE_KEY)) is not None:
        if timing.terminal_body_end is None:
            timing.rids.setdefault(rid, False)
            return timing
    return None


def mark_http_log_eligible(request: Request, rid: str) -> None:
    timing = request.scope.get(_SCOPE_KEY)
    if timing is not None and rid in timing.rids:
        timing.rids[rid] = True


class HttpLifecycleMiddleware:
    def __init__(self, app, get_logger):
        self.app = app
        self.get_logger = get_logger

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT"):
            return await self.app(scope, receive, send)
        logger = self.get_logger()
        if logger is None or not logger.lifecycle_active:
            return await self.app(scope, receive, send)
        path = scope["path"].removeprefix(scope.get("root_path", ""))
        if path not in _GENERATION_PATHS:
            return await self.app(scope, receive, send)

        timing = _HttpTiming()
        scope[_SCOPE_KEY] = timing

        async def timed_send(message):
            if message["type"] != "http.response.body":
                return await send(message)
            timing.attempts += 1
            start = perf_counter()
            try:
                await send(message)
            except asyncio.CancelledError:
                timing.outcome = "cancelled"
                raise
            except Exception:
                timing.outcome = "send_error"
                raise
            finally:
                end = perf_counter()
                wait = end - start
                timing.total_wait += wait
                timing.max_wait = max(timing.max_wait, wait)
            if message.get("body"):
                timing.nonempty_bodies += 1
                if timing.first_body_start is None:
                    timing.first_body_start = start
                timing.last_body_end = end
            if not message.get("more_body", False):
                timing.terminal_body_end = end
                timing.outcome = "complete"

        try:
            await self.app(scope, receive, timed_send)
        except asyncio.CancelledError:
            timing.outcome = "cancelled"
            raise
        except Exception:
            if timing.outcome == "incomplete":
                timing.outcome = "app_error"
            raise
        finally:
            del scope[_SCOPE_KEY]
            if timing.rids and logger.lifecycle_active:
                rids = [
                    rid
                    for rid, eligible in timing.rids.items()
                    if eligible or logger.log_exceeded_ms <= 0
                ]
                if rids:
                    logger.log_http_finished(rids, timing.summary())
