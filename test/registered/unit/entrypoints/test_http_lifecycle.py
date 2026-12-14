"""ASGI response timing is local to one exchange, not its token or rid count."""

import asyncio
import json
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from starlette.requests import Request

from sglang.srt.entrypoints.http_lifecycle import (
    HttpLifecycleMiddleware,
    register_http_lifecycle,
)
from sglang.srt.utils.request_logger import RequestLogger
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHttpLifecycle(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.logger = RequestLogger(True, 0, "json", None, log_requests_lifecycle=True)
        self.target = logging.getLogger(__name__)
        self.logger.targets = [self.target]
        self.logger.log_exceeded_ms = 0
        self.scope = {
            "type": "http",
            "method": "POST",
            "path": "/mounted/generate",
            "root_path": "/mounted",
            "headers": [],
        }

    def test_times_awaited_sends_without_counting_empty_frames_as_data(self):
        now = 0
        messages = [
            {"type": "http.response.start", "status": 200, "headers": []},
            {"type": "http.response.body", "more_body": True},
            {"type": "http.response.body", "body": b"private", "more_body": True},
            {"type": "http.response.body", "body": b"second", "more_body": True},
            {"type": "http.response.body"},
        ]
        sent = []

        async def sink(message):
            nonlocal now
            now += 2
            sent.append(message)

        async def app(scope, receive, send):
            nonlocal now
            timing = register_http_lifecycle(Request(scope), "rid")
            await send(messages[0])
            await send(messages[1])
            timing.mark_handoff()  # t=4
            now += 1
            await send(messages[2])  # t=5..7
            await send(messages[3])  # t=7..9
            await send(messages[4])  # t=9..11
            now += 100  # App cleanup is not part of the last send.

        middleware = HttpLifecycleMiddleware(app, lambda: self.logger)
        with patch(
            "sglang.srt.entrypoints.http_lifecycle.perf_counter", lambda: now
        ), self.assertLogs(self.target) as logs:
            asyncio.run(middleware(self.scope, None, sink))
        self.assertEqual(sent, messages)
        self.assertIsNone(register_http_lifecycle(Request(self.scope), "late"))
        (event,) = [json.loads(record.getMessage()) for record in logs.records]
        self.assertEqual(event["event"], "request.http_finished")
        self.assertEqual(event["rids"], ["rid"])
        self.assertNotIn("private", logs.output[0])
        self.assertEqual(
            event["http"],
            {
                "outcome": "complete",
                "body_send_attempts": 4,
                "nonempty_body_sends": 2,
                "body_send_wait_total_ms": 8000,
                "body_send_wait_max_ms": 2000,
                "first_body_send_start_ms": 5000,
                "last_body_send_end_ms": 9000,
                "terminal_body_send_end_ms": 11000,
                "first_handoff_to_first_body_ms": 1000,
            },
        )

    def test_one_http_event_for_eligible_batch_members_only(self):
        self.logger.log_exceeded_ms = 500

        async def sink(message):
            pass

        async def app(scope, receive, send):
            request = Request(scope)
            for rid, duration in [("fast", 0.1), ("slow", 0.5)]:
                register_http_lifecycle(request, rid).mark_handoff()
                self.logger.log_finished_request(
                    SimpleNamespace(rid=rid),
                    {"meta_info": {"e2e_latency": duration}},
                    request,
                    lifecycle={},
                )
            await send({"type": "http.response.body", "body": b"batch"})

        middleware = HttpLifecycleMiddleware(app, lambda: self.logger)
        with self.assertLogs(self.target) as logs:
            asyncio.run(middleware(self.scope, None, sink))
        finished, http = [json.loads(record.getMessage()) for record in logs.records]
        self.assertEqual((finished["event"], finished["rid"]), ("request.finished", "slow"))
        self.assertEqual((http["event"], http["rids"]), ("request.http_finished", ["slow"]))
        self.assertNotIn("first_handoff_to_first_body_ms", http["http"])
        self.logger.log_exceeded_ms = 501
        with self.assertNoLogs(self.target):
            asyncio.run(middleware(self.scope, None, sink))

    def test_cancelled_send_is_attempted_but_not_completed(self):
        async def sink(message):
            raise asyncio.CancelledError

        async def app(scope, receive, send):
            register_http_lifecycle(Request(scope), "rid").mark_handoff()
            await send({"type": "http.response.body", "body": b"not sent"})

        middleware = HttpLifecycleMiddleware(app, lambda: self.logger)
        with self.assertLogs(self.target) as logs, self.assertRaises(asyncio.CancelledError):
            asyncio.run(middleware(self.scope, None, sink))
        http = json.loads(logs.records[0].getMessage())["http"]
        self.assertEqual(http["outcome"], "cancelled")
        self.assertEqual(http["body_send_attempts"], 1)
        self.assertEqual(http["nonempty_body_sends"], 0)
        self.assertNotIn("terminal_body_send_end_ms", http)
        self.assertNotIn("first_handoff_to_first_body_ms", http)


if __name__ == "__main__":
    unittest.main()
