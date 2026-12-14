"""Batch-scoped IPC timestamps and per-request output-message latency summaries."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from time import monotonic_ns

import msgspec


@lru_cache(maxsize=1)
def _clock_domain() -> str | None:
    # A hostname can be reused by containers on different machines. Linux boot
    # ID plus time namespace identifies a common CLOCK_MONOTONIC origin. Fail
    # closed when procfs is unavailable; local detokenizer spans still work.
    try:
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        try:
            namespace = os.readlink("/proc/self/ns/time")
        except FileNotFoundError:
            # Before Linux 5.6, CLOCK_MONOTONIC had no time namespaces.
            # On newer kernels a hidden namespace must not imply a shared clock.
            release = re.match(r"^(\d+)\.(\d+)", os.uname().release)
            if not release or tuple(map(int, release.groups())) >= (5, 6):
                return None
            namespace = "host"
    except OSError:
        return None
    return f"{boot_id}/{namespace}" if boot_id and namespace else None


class OutputBatchTiming(msgspec.Struct, array_like=True):
    """Shared by rows in one output message; timestamps survive router hops."""

    scheduler_clock: str | None
    scheduler_send_ns: int
    detokenizer_clock: str | None = None
    detokenizer_recv_ns: int | None = None
    detokenizer_done_ns: int | None = None
    detokenizer_send_ns: int | None = None

    @classmethod
    def scheduler_sending(cls) -> OutputBatchTiming:
        return cls(_clock_domain(), monotonic_ns())

    def detokenizer_received(self) -> None:
        self.detokenizer_recv_ns = monotonic_ns()
        self.detokenizer_clock = _clock_domain()

    def detokenizer_processed(self) -> None:
        self.detokenizer_done_ns = monotonic_ns()

    def detokenizer_sending(self) -> None:
        self.detokenizer_send_ns = monotonic_ns()

    def tokenizer_received(self) -> dict[str, int]:
        """Record once after receive/deserialization, not once per row.

        IPC spans include sender serialization, routing, queue residence and
        receiver deserialization. Processing is elapsed batch time, not CPU.
        Missing/mismatched clock domains yield no inter-process measurement.
        """
        now = monotonic_ns()
        clock = _clock_domain()
        if self.detokenizer_recv_ns is None:
            if clock is not None and clock == self.scheduler_clock:
                return {"scheduler_to_tokenizer_direct": now - self.scheduler_send_ns}
            return {}

        spans = {}
        if (
            self.scheduler_clock is not None
            and self.scheduler_clock == self.detokenizer_clock
        ):
            spans["scheduler_to_detokenizer"] = (
                self.detokenizer_recv_ns - self.scheduler_send_ns
            )
        if self.detokenizer_done_ns is not None:
            spans["detokenizer_processing"] = (
                self.detokenizer_done_ns - self.detokenizer_recv_ns
            )
            if self.detokenizer_send_ns is not None:
                spans["detokenizer_before_send"] = (
                    self.detokenizer_send_ns - self.detokenizer_done_ns
                )
        if (
            self.detokenizer_send_ns is not None
            and clock is not None
            and clock == self.detokenizer_clock
        ):
            spans["detokenizer_to_tokenizer"] = now - self.detokenizer_send_ns
        return spans


@dataclass(slots=True)
class _StageTotals:
    first_ns: int
    total_ns: int = 0
    max_ns: int = 0
    count: int = 0


@dataclass(slots=True)
class OutputTimingSummary:
    """Bounded per-request state. Counts are observed intervals, not tokens."""

    _stages: dict[str, _StageTotals] = field(default_factory=dict)

    def observe(self, sample: dict[str, int]) -> None:
        for name, ns in sample.items():
            self._observe_ns(name, ns)

    def observe_interval(self, stage: str, seconds: float) -> None:
        """Accumulate a worker-local elapsed interval measured in seconds."""
        self._observe_ns(stage, round(seconds * 1e9))

    def _observe_ns(self, stage: str, ns: int) -> None:
        totals = self._stages.get(stage)
        if totals is None:
            self._stages[stage] = totals = _StageTotals(ns)
        totals.count += 1
        totals.total_ns += ns
        totals.max_ns = max(totals.max_ns, ns)

    def as_dict(self) -> dict:
        return {
            name: {
                "count": totals.count,
                "first_ms": totals.first_ns / 1e6,
                "total_ms": totals.total_ns / 1e6,
                "max_ms": totals.max_ns / 1e6,
            }
            for name, totals in self._stages.items()
        }
