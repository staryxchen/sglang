"""Pair a decode lifecycle's receipt clock with its prefill bootstrap peer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Mapping

from sglang.srt.observability.output_lifecycle import _clock_domain

_WALL = "X-SGLang-Prefill-Realtime-Ns"
_MONO = "X-SGLang-Prefill-Monotonic-Ns"
_DOMAIN = "X-SGLang-Prefill-Clock-Id"
_MAX_RTT_NS = 100_000_000
_MAX_AGE_NS = 30_000_000_000
_MAX_CLOCK_STEP_NS = 1_000_000


def clock_reading() -> tuple[int, int]:
    return time.time_ns(), time.perf_counter_ns()


def bootstrap_clock_headers() -> dict[str, str]:
    domain = _clock_domain()
    wall, mono = clock_reading()
    headers = {_WALL: str(wall), _MONO: str(mono)}
    if domain:
        headers[_DOMAIN] = domain
    return headers


@dataclass(frozen=True, slots=True)
class PrefillClockSample:
    # Log metadata is read-only once published; the monotonic midpoint stays local.
    metadata: dict
    sampled_mono_ns: int

    def applies(
        self, received_ns: int, received_mono_ns: int, event_mono_ns: int
    ) -> bool:
        age = received_mono_ns - self.sampled_mono_ns
        # The lifecycle projects all of its times from one receipt-time wall
        # anchor. Never use a sample taken on the other side of a wall step.
        if (
            abs(age) > _MAX_AGE_NS
            or abs(event_mono_ns - self.sampled_mono_ns) > _MAX_AGE_NS
            or abs(received_ns - self.metadata["sampled_at_ns"] - age)
            > _MAX_CLOCK_STEP_NS
        ):
            return False
        wall, mono = clock_reading()
        epoch_change = (wall - mono) - (received_ns - received_mono_ns)
        return abs(epoch_change) <= _MAX_CLOCK_STEP_NS


class PrefillClockCache:
    """One slot per prefill endpoint on this decode worker; no network on lookup."""

    def __init__(self):
        self.samples: dict[str, PrefillClockSample] = {}

    def observe(
        self,
        addr: str,
        headers: Mapping[str, str],
        start: tuple[int, int],
        end: tuple[int, int],
    ) -> None:
        wall, mono = start
        wall_rtt, mono_rtt = end[0] - wall, end[1] - mono
        p_wall = headers.get(_WALL)
        p_mono = headers.get(_MONO)
        domain = headers.get(_DOMAIN)
        if not (
            isinstance(domain, str)
            and 0 < len(domain) <= 128
            and all(
                isinstance(v, str) and 0 < len(v) <= 19 and v.isascii() and v.isdigit()
                for v in (p_wall, p_mono)
            )
            and int(p_wall) > 0
            and int(p_mono) > 0
            and 0 <= wall_rtt <= _MAX_RTT_NS
            and 0 <= mono_rtt <= _MAX_RTT_NS
            and abs(wall_rtt - mono_rtt) <= _MAX_CLOCK_STEP_NS
        ):
            self.samples.pop(addr, None)
            return
        midpoint = wall + wall_rtt // 2
        self.samples[addr] = PrefillClockSample(
            metadata={
                "bootstrap_addr": addr,
                "clock_id": domain,
                "wall_minus_mono_ns": int(p_wall) - int(p_mono),
                "sampled_at_ns": midpoint,
                "offset_ns": int(p_wall) - midpoint,
                # Encloses the instant P stamped the response, not clock drift
                # before/after this round trip. Round odd RTTs outward.
                "error_ns": (max(wall_rtt, mono_rtt) + 1) // 2,
            },
            sampled_mono_ns=mono + mono_rtt // 2,
        )
