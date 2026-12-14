#!/usr/bin/env python3
"""Inspect PD request logs offline. Requires only Python 3.8+ (standard library)."""

import argparse
import ast
import gzip
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from ipaddress import IPv6Address
from pathlib import Path
from typing import Optional, Tuple

ROLES = ("prefill", "decode")
TERMINAL = ("finished", "aborted")
# Keep these wire limits in sync with the bootstrap clock sampler. The error is
# the half-round-trip bound at sampling time, not a guarantee against drift.
MAX_CLOCK_AGE_NS = 30_000_000_000
MAX_CLOCK_ERROR_NS = 50_000_000
MAX_WALL_STEP_NS = 1_000_000
# Only inspect the logger envelope, never interpret markers in the prompt/output.
PREFIX = re.compile(r"^(?:\s*\[[^\]]*\])*\s*")
QUOTED = r"""(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")"""
TEXT_FIELDS = re.compile(r"\b(rid|bootstrap_room)=(" + QUOTED + r"|-?\d+)|" + QUOTED)


def text_record(body):
    kind = "request.finished" if body.startswith("Finish:") else "request.received"
    obj = {}
    for match in TEXT_FIELDS.finditer(body):
        if match[1] and match[1] not in obj:
            obj[match[1]] = ast.literal_eval(match[2])
        if len(obj) == 2:
            break
    record = {"event": kind, "rid": obj.get("rid"), "obj": obj}
    if kind == "request.finished" and ", lifecycle={" in body:
        record["lifecycle"] = ast.literal_eval(body.rsplit(", lifecycle=", 1)[1])
    return record


def records(files):
    for role, path in files:
        opener = gzip.open if path.suffix == ".gz" else open
        bad = 0
        with opener(path, "rt", encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if "bootstrap_room" not in line:
                    continue
                body = line[PREFIX.match(line).end() :]
                try:
                    if body.startswith("{"):
                        e = json.loads(body)
                    elif body.startswith(("Finish: obj=", "Receive: obj=")):
                        e = text_record(body)
                    else:
                        continue
                except (ValueError, SyntaxError, RecursionError):
                    bad += 1
                    continue
                if isinstance(e, dict):
                    yield role, e
        if bad:
            print(
                f"warning: {path}: skipped {bad} malformed record(s)", file=sys.stderr
            )


def display(value):
    return str(value).encode("unicode_escape").decode("ascii")


@dataclass(frozen=True)
class _BootstrapSample:
    bootstrap_addr: str
    clock_id: str
    wall_minus_mono_ns: int
    offset_ns: int
    error_ns: int
    sampled_at_ns: int

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict):
            return None
        addr = data.get("bootstrap_addr")
        clock_id = data.get("clock_id")
        wall_minus_mono = data.get("wall_minus_mono_ns")
        offset, error, midpoint = (
            data.get(k) for k in ("offset_ns", "error_ns", "sampled_at_ns")
        )
        # NetworkAddress serializes the endpoint as host:port or [IPv6]:port.
        endpoint = isinstance(addr, str) and re.fullmatch(
            r"(?:[\w.-]+|\[[\w.:%-]+\]):([0-9]{1,5})", addr, re.ASCII
        )
        if endpoint and addr.startswith("["):
            try:
                IPv6Address(addr[1 : addr.index("]")].split("%", 1)[0])
            except ValueError:
                return None
        if not (
            endpoint
            and 0 < int(endpoint[1]) <= 65535
            and isinstance(clock_id, str)
            and 0 < len(clock_id.strip()) <= 128
            and all(type(n) is int for n in (offset, error, midpoint, wall_minus_mono))
            and 0 < midpoint < 2**63
            and 0 < midpoint + offset < 2**63
            and 0 <= error <= MAX_CLOCK_ERROR_NS
        ):
            return None
        return cls(addr, clock_id, wall_minus_mono, offset, error, midpoint)


@dataclass
class Trace:
    # Equal timestamps retain the order in the authoritative summary.
    history: list = field(default_factory=list)
    live: dict = field(default_factory=dict)
    issues: set = field(default_factory=set)
    metrics: dict = field(default_factory=dict)
    clock_fields: dict = field(default_factory=dict)
    clock_issue: str = ""

    def _read_clock_fields(self, record):
        # A request pins one bootstrap sample; it can be absent on early events.
        for key in ("clock_id", "bootstrap_addr", "wall_minus_mono_ns", "prefill_clock"):
            value = record.get(key)
            if value is None:
                continue
            if key == "prefill_clock":
                value = _BootstrapSample.parse(value)
            elif key == "wall_minus_mono_ns":
                if type(value) is not int:
                    value = None
            elif not isinstance(value, str) or not value.strip():
                value = None
            if value is None:
                self.clock_issue = f"invalid {key}"
            elif key in self.clock_fields and value != self.clock_fields[key]:
                self.clock_issue = f"conflicting {key}"
            else:
                self.clock_fields[key] = value

    def add(self, event, life, detail, source):
        kind = event["event"]
        if kind == "request.transition":
            if detail:
                self._read_clock_fields(event)
            if source == "finished":
                return
            key = (event.get("timestamp_ns"), event.get("to"))
            if not valid(key) or "from" not in event:
                self.issues.add("invalid transition")
                return
            edge = (event["from"], event.get("prev_ms"))
            if key in self.live and self.live[key] != edge:
                self.issues.add("conflicting transitions")
            self.live[key] = edge
            return
        if kind != "request.finished" or not life:
            return
        scheduler = life.get("scheduler") or {}
        if detail:
            if isinstance(scheduler, dict):
                self._read_clock_fields(scheduler)
            for group, values in (
                (
                    "state_ms",
                    scheduler.get("state_ms") if isinstance(scheduler, dict) else None,
                ),
                ("api", life.get("api")),
                ("output", life.get("output")),
            ):
                if isinstance(values, dict) and values:
                    self.metrics[group] = values
        if source == "transition":
            return
        if not isinstance(scheduler, dict) or not isinstance(
            scheduler.get("stage_history", []), list
        ):
            self.issues.add("invalid scheduler summary")
            return
        history = []
        for row in scheduler.get("stage_history", []):
            key = (
                (row.get("timestamp_ns"), row.get("stage"))
                if isinstance(row, dict)
                else (None, None)
            )
            if valid(key):
                history.append(key)
            else:
                self.issues.add("invalid history entry")
        if history:
            if self.history and self.history != history:
                self.issues.add("conflicting summaries")
            if not self.history or len(history) > len(self.history):
                self.history = history

    def timeline(self):
        known = set(self.history)
        rows = self.history + [key for key in self.live if key not in known]
        issues = set(self.issues)
        if self.history and rows != self.history:
            issues.add("transition outside summary")
        if any(a[0] > b[0] for a, b in zip(self.history, self.history[1:])):
            issues.add("unordered summary")
        rows.sort(key=lambda row: row[0])
        if not rows:
            issues.add("no scheduler stages")
        elif rows[0][1] != "prepare":
            issues.add("missing start")
        if rows and rows[-1][1] not in TERMINAL:
            issues.add("no terminal stage")
        gaps = set()
        for i, key in enumerate(rows):
            if i and rows[i - 1][1] in TERMINAL:
                issues.add("stage after terminal")
            if key not in self.live:
                continue
            before, elapsed = self.live[key]
            previous = rows[i - 1] if i else None
            if before != (previous[1] if previous else None) or (
                previous
                and isinstance(elapsed, (float, int))
                and abs((key[0] - previous[0]) / 1e6 - elapsed) > 0.002
            ):
                gaps.add(i)
                issues.add("broken transition chain")
        return rows, gaps, sorted(issues)


def valid(key):
    return (
        type(key[0]) is int
        and 0 < key[0] < 2**63
        and isinstance(key[1], str)
        and bool(key[1])
    )


def load(files, target, source):
    rooms = defaultdict(dict)
    for role, e in records(files):
        if e.get("event") not in (
            "request.received",
            "request.transition",
            "request.finished",
        ):
            continue
        life = e.get("lifecycle") or {}
        obj = e.get("obj") or {}
        if not isinstance(life, dict):
            continue
        room = life.get("bootstrap_room", e.get("bootstrap_room"))
        if room is None and isinstance(obj, dict):
            room = obj.get("bootstrap_room")
        rid = e.get("rid")
        if isinstance(room, list) and isinstance(rid, list) and len(room) == len(rid):
            pairs = zip(room, rid)
        else:
            pairs = ((room, rid),)
        for number, request_id in pairs:
            if type(number) is not int and not (
                isinstance(number, str) and re.fullmatch(r"-?[0-9]{1,20}", number)
            ):
                continue
            room_id = str(int(number))
            if target is not None and room_id != target:
                continue
            streams = rooms[room_id]
            key = (role, str(request_id or "<unknown>"))
            if key not in streams:
                streams[key] = Trace()
            trace = streams[key]
            if not isinstance(request_id, str) or not request_id:
                trace.issues.add("missing scalar request ID")
            if life.get("role", e.get("role", role)) != role:
                trace.issues.add("event role disagrees with file role")
            trace.add(e, life, target is not None, source)
    return rooms


@dataclass
class _Lane:
    role: str
    label: str
    rid: str
    trace: Trace
    rows: list
    gaps: set
    issues: list


def _lanes(streams):
    lanes = {}
    for role in ROLES:
        matches = sorted((rid, t) for (r, rid), t in streams.items() if r == role)
        lanes[role] = [
            _Lane(
                role,
                role.upper() if len(matches) == 1 else f"{role.upper()}#{i}",
                rid,
                trace,
                *trace.timeline(),
            )
            for i, (rid, trace) in enumerate(matches, 1)
        ]
    return lanes


def describe(lanes):
    labels = []
    complete = True
    for group in lanes.values():
        if len(group) != 1:
            labels.append("missing" if not group else f"{len(group)} RIDs")
            complete = False
            continue
        lane = group[0]
        labels.append(display(lane.rows[-1][1]) if lane.rows else "no stages")
        complete &= not lane.issues
    return ("complete" if complete else "partial"), labels


class Palette:
    """Apply ANSI styles to already-padded cells, never to their width."""

    def __init__(self, mode):
        self.enabled = mode == "always" or (
            mode == "auto"
            and sys.stdout.isatty()
            and not os.environ.get("NO_COLOR")
            and os.environ.get("TERM") != "dumb"
        )

    def paint(self, text, code):
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def state(self, label, width=0):
        text = label.ljust(width)
        if label in ("complete", "COMPLETE", "finished"):
            return self.paint(text, "32")
        if label == "aborted":
            return self.paint(text, "1;31")
        if label in ("partial", "PARTIAL", "missing", "no stages") or label.endswith(
            " RIDs"
        ):
            return self.paint(text, "33")
        return text

    def role(self, role, text):
        return self.paint(text, "1;36" if role == "prefill" else "1;35")


def _utc(ns):
    sec, nano = divmod(ns, 10**9)
    return (
        datetime.fromtimestamp(sec, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        + f".{nano:09d}"
    )


def _interval_bar(start, end, span, width=28):
    # All arguments are integer nanoseconds relative to this axis.
    first = min(width - 1, start * width // max(span, 1))
    if end is None or start == end:
        return (" " * first + "|").ljust(width)
    stop = max(first + 1, (end * width + span - 1) // span)
    return (" " * first + "=" * (stop - first)).ljust(width)


def _bootstrap_alignment(prefill, decode, rows):
    for trace in (prefill, decode):
        if trace.clock_issue:
            return None, trace.clock_issue
        if trace.issues & {
            "missing scalar request ID",
            "event role disagrees with file role",
        }:
            return None, "ambiguous request identity"
    sample = decode.clock_fields.get("prefill_clock")
    if sample is None:
        return None, "no decode bootstrap sample"
    if prefill.clock_fields.get("clock_id") != sample.clock_id:
        return None, "prefill scheduler clock does not match the bootstrap clock"
    anchor = prefill.clock_fields.get("wall_minus_mono_ns")
    if anchor is None or abs(anchor - sample.wall_minus_mono_ns) > MAX_WALL_STEP_NS:
        return None, (
            "prefill wall/monotonic anchor missing or inconsistent with bootstrap"
        )
    for trace in (prefill, decode):
        addr = trace.clock_fields.get("bootstrap_addr")
        if addr is not None and addr != sample.bootstrap_addr:
            return None, "request bootstrap address does not match the sample"
    age = max(abs(rows[i][0] - sample.sampled_at_ns) for i in (0, -1))
    if age > MAX_CLOCK_AGE_NS:
        return None, "bootstrap sample more than 30 s from a visible decode stage"
    return (sample.offset_ns, sample.error_ns), (
        f"bootstrap {display(sample.bootstrap_addr)}; sampled at "
        f"{_utc(sample.sampled_at_ns)} D UTC; farthest D stage {age / 1e9:.3f} s"
    )


@dataclass
class _Entry:
    lane: _Lane
    stage: str
    local_ns: int
    start_ns: int
    duration_ns: Optional[int]
    gap: bool

    @property
    def end_ns(self):
        return None if self.duration_ns is None else self.start_ns + self.duration_ns


@dataclass
class _Timeline:
    lanes: dict
    entries: list
    origin: int
    clock: Optional[Tuple[int, int]]  # P-minus-D offset and error bound in ns.
    calibration: str
    sampled: bool

    @property
    def span(self):
        return self.entries[-1].start_ns if self.entries else 0


def _timeline(streams, clock):
    lanes = _lanes(streams)
    paired = all(len(group) == 1 and group[0].rows for group in lanes.values())
    sampled = paired and clock is None
    calibration = ""
    if not paired:
        clock = None
    elif sampled:
        p, d = lanes["prefill"][0], lanes["decode"][0]
        clock, calibration = _bootstrap_alignment(p.trace, d.trace, d.rows)
    else:
        clock = tuple(clock)
        calibration = "user calibration"

    origin = 0
    if clock is not None:
        origin = min(
            lanes["prefill"][0].rows[0][0], lanes["decode"][0].rows[0][0] + clock[0]
        )
    entries = []
    for group in lanes.values():
        for lane in group:
            if not lane.rows:
                continue
            if clock is None:
                shift = -lane.rows[0][0]  # Each RID has an independent origin.
            else:
                shift = (clock[0] if lane.role == "decode" else 0) - origin
            for i, (ns, stage) in enumerate(lane.rows):
                duration = None
                if i + 1 < len(lane.rows) and i + 1 not in lane.gaps:
                    duration = lane.rows[i + 1][0] - ns
                entries.append(
                    _Entry(lane, stage, ns, ns + shift, duration, i in lane.gaps)
                )
    # Stable sort preserves source order for equal timestamps.
    entries.sort(key=lambda entry: entry.start_ns)
    return _Timeline(lanes, entries, origin, clock, calibration, sampled)


_ORDER_NOTE = "cross-role order within the error bound is unknown."
_DRIFT_NOTE = (
    "The bound is for the sample only; drift or clock steps away "
    "from the sample are not bounded."
)
_LOCAL_NOTE = (
    "UNALIGNED: stream-relative order, each RID starts at 0 ms; "
    "cross-host order and overlap are unknown. No shared interval axis."
)


def _axis_title(timeline):
    if timeline.clock is None:
        return _LOCAL_NOTE
    offset, error = timeline.clock
    return f"SHARED AXIS ({timeline.calibration}): P UTC = D UTC + {offset} ns, +/- {error} ns"


def _role_warning(role, group):
    if not group:
        return f"{role.upper()}: no records"
    if len(group) > 1:
        return f"{role.upper()}: multiple RIDs; do not treat as one request"
    return ""


def _show_stages(timeline, palette):
    if not timeline.entries:
        return
    aligned = timeline.clock is not None
    if aligned:
        print(
            f"  Nominal positions from {_utc(timeline.origin)} P UTC; "
            f"axis: 0..{timeline.span / 1e6:.3f} ms; {_ORDER_NOTE}"
        )
    width = max(len(entry.lane.label) for entry in timeline.entries)
    start_title = "start ms" if aligned else "stream ms"
    interval_title = f"  {'interval':28}" if aligned else ""
    print(
        f"\n  {'role':{width}}  {start_title:>11}  "
        f"{'in stage ms':>11}{interval_title}  stage"
    )
    for entry in timeline.entries:
        lane = entry.lane
        start, duration = entry.start_ns, entry.duration_ns
        interval = ""
        if aligned:
            interval = "  " + palette.role(
                lane.role, _interval_bar(start, entry.end_ns, timeline.span)
            )
        elapsed = "-" if duration is None else f"{duration / 1e6:.3f}"
        note = palette.paint("  [gap before entry]", "33") if entry.gap else ""
        print(
            f"  {palette.role(lane.role, lane.label.ljust(width))}  {start / 1e6:11.3f}  "
            f"{elapsed:>11}{interval}  {palette.state(display(entry.stage))}{note}"
        )


def show(room, timeline, palette):
    status, _ = describe(timeline.lanes)
    print(f"{palette.paint(f'ROOM {room}', '1')}  |  {palette.state(status.upper())}")
    for role, group in timeline.lanes.items():
        warning = _role_warning(role, group)
        if warning:
            print(palette.paint("  " + warning, "33"))
        for lane in group:
            first = (
                f"  |  first entry: {_utc(lane.rows[0][0])} local UTC" if lane.rows else ""
            )
            print(f"  {palette.role(role, lane.label)}  RID  {display(lane.rid)}{first}")
            if lane.issues:
                print(palette.paint("    Evidence: " + "; ".join(lane.issues), "33"))

    print("\n" + _axis_title(timeline))
    if timeline.clock is not None and timeline.sampled:
        print("  " + _DRIFT_NOTE)
    elif timeline.clock is None and timeline.calibration:
        print(f"  Calibration unavailable: {timeline.calibration}.")
    _show_stages(timeline, palette)

    for role, group in timeline.lanes.items():
        for lane in group:
            if lane.trace.metrics:
                print(f"\n  {palette.role(role, lane.label)} SUMMARIES")
            for heading, values in lane.trace.metrics.items():
                print("  " + palette.paint(heading.upper(), "1"))
                for name, value in _metric_values(values):
                    print(f"    {name:35} {value}")


def _metric_values(values):
    for name, value in values.items():
        if isinstance(value, dict):
            value = "  ".join(f"{k}={fmt(v)}" for k, v in value.items())
        yield display(name), fmt(value)


def fmt(value):
    return f"{value:.3f}" if isinstance(value, float) else display(value)


# Inline assets keep a copied script and its generated report self-contained.
_REPORT_CSS = """
:root { color-scheme:light; --ink:#172d3d; --muted:#4e6372; --line:#d5e0e5;
  --p:#006660; --d:#654299; --warn:#884900; }
* { box-sizing:border-box }
body { margin:0; background:#f1f5f5; color:var(--ink); font:15px/1.5 system-ui,sans-serif }
main { max-width:1360px; margin:auto; padding:clamp(12px,3vw,46px) }
header,section { border:1px solid var(--line); border-radius:16px; margin-bottom:18px;
  background:white; padding:clamp(16px,2.2vw,32px) }
header { background:#142e3d; color:white; border-top:4px solid #49bbaa }
h1,h2,h3,p { margin:0 0 .55em }
h1 { font-size:clamp(25px,4vw,40px); letter-spacing:-.035em; overflow-wrap:anywhere }
h2 { font-size:21px } h3 { font-size:16px } small,.muted,caption { color:var(--muted) }
.eyebrow { font-size:12px; text-transform:uppercase; font-weight:750; letter-spacing:.16em }
.tags,.cards { display:flex; gap:10px; flex-wrap:wrap }
.tags span { border:1px solid #73939d; border-radius:20px; padding:3px 12px }
.cards article { flex:1 1 280px; min-width:0; background:#f7f9fa; padding:14px;
  border-radius:8px; border-left:4px solid var(--role) }
.prefill,[data-role=prefill] { --role:var(--p) } .decode,[data-role=decode] { --role:var(--d) }
.role { color:var(--role); font-weight:750; font-size:13px; white-space:nowrap }
.warn { color:var(--warn); font-weight:650 } .cards p:last-child { margin:0 }
code,.num,.axis { font-family:ui-monospace,monospace; font-variant-numeric:tabular-nums }
code,summary,dd { overflow-wrap:anywhere }
.scroll { overflow-x:auto } :focus-visible { outline:3px solid #007eac; outline-offset:2px }
table { border-collapse:collapse; width:100%; font-size:14px }
caption { text-align:left; padding-bottom:12px } th,td { text-align:left; padding:9px 7px;
  border-bottom:1px solid var(--line); vertical-align:top } thead { background:#edf3f5 }
tbody tr:hover { background:#f7fafa } .num { white-space:nowrap; text-align:right }
summary { cursor:pointer; font-weight:600 } details p { margin:.4em 0; color:var(--muted) }
.plot { width:33%; min-width:180px } .axis { display:flex; justify-content:space-between;
  font-size:11px; font-weight:500 } .track { position:relative; height:19px; border-inline:1px solid var(--line);
  background:repeating-linear-gradient(to right,#d4dee3 0 1px,transparent 1px 25%) }
.mark { position:absolute; top:5px; height:9px; background:var(--role); border-radius:3px }
.interval { min-width:2px } .point,.unknown { width:7px; height:7px; top:6px;
  transform:translateX(-50%) rotate(45deg); border-radius:0 }
.unknown { border:2px solid var(--role); background:white }
dl { margin:.5em 0 } dl div { display:flex; justify-content:space-between; gap:1em;
  padding:4px 0; border-bottom:1px solid var(--line) } dt,dd { margin:0; overflow-wrap:anywhere }
@media print { main { padding:0 } .scroll { overflow:visible } tr,article { break-inside:avoid } }
"""


def _ms(ns):
    """Exact relative milliseconds; never round a short interval down to zero."""
    if ns is None:
        return "—"
    whole, fraction = divmod(ns, 1_000_000)
    digits = f"{fraction:06d}".rstrip("0").ljust(3, "0")
    return f"{whole}.{digits}"


def _html_stage(entry, span):
    lane, start, duration = entry.lane, entry.start_ns, entry.duration_ns
    local = f"{_utc(entry.local_ns)} local UTC"
    known = "" if duration is None else f' data-duration-ns="{duration}"'
    gap = '<small class="warn">gap before entry</small>' if entry.gap else ""
    plot = ""
    if span is not None:
        # Percentages only control drawing. Labels and detail fields retain all ns.
        style = f"left:{100 * start / max(span, 1):.8f}%"
        if duration:
            shape = "interval"
            style += f";width:{100 * duration / span:.8f}%"
        else:
            shape = "unknown" if duration is None else "point"
        plot = (
            '<td class="plot"><div class="track" aria-hidden="true">'
            f'<span class="mark {shape}" style="{style}"></span></div></td>'
        )
    return (
        f'<tr data-role="{lane.role}" data-start-ns="{start}"{known}>'
        f'<td class="role">{escape(lane.label)}</td>'
        f"<td><details><summary>{escape(display(entry.stage))}</summary>"
        f"<p>RID: <code>{escape(display(lane.rid))}</code><br>"
        f"Stage entry: <code>{local}</code><br>"
        f"Local timestamp: <code>{entry.local_ns} ns</code></p></details>{gap}</td>"
        f'<td class="num">{_ms(start)}</td><td class="num">{_ms(entry.end_ns)}</td>'
        f'<td class="num">{_ms(duration)}</td>{plot}</tr>'
    )


def _html_timeline(timeline):
    if not timeline.entries:
        return "<p>No scheduler stages to display for this source.</p>"
    aligned = timeline.clock is not None
    axis = ""
    if aligned:
        ticks = "<span>0 ms</span>"
        if timeline.span:
            ticks += f"<span>{_ms(timeline.span)} ms</span>"
        axis = f'<th scope="col" class="plot">Nominal interval<div class="axis">{ticks}</div></th>'
    caption = (
        "Times are relative to the shared origin. Bars show known intervals; "
        "a filled diamond marks zero duration and an open diamond marks an entry with no known end."
        if aligned
        else "Times are relative to each RID’s first entry; do not compare positions across streams."
    )
    rows = "".join(
        _html_stage(entry, timeline.span if aligned else None)
        for entry in timeline.entries
    )
    return (
        '<div class="scroll" role="region" aria-label="Stage timeline" tabindex="0">'
        f'<table id="timeline"><caption>{caption} An em dash means unknown, not zero. '
        "Expand a stage for its RID and original timestamp.</caption><thead><tr>"
        '<th scope="col">Stream</th><th scope="col">Stage</th>'
        '<th scope="col" class="num">Start (ms)</th><th scope="col" class="num">End (ms)</th>'
        f'<th scope="col" class="num">Duration (ms)</th>{axis}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


def _html_report(room, timeline, source):
    status, _ = describe(timeline.lanes)
    room = escape(display(room))
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Room {room} | PD lifecycle</title><style>{_REPORT_CSS}</style></head>"
        '<body><main><header><p class="eyebrow">PD lifecycle &nbsp;/&nbsp; Request timeline</p>'
        f'<h1>Room {room}</h1><div class="tags"><span>Coverage: {status.upper()}</span>'
        f"<span>Stage source: {escape(source)}</span><span>{len(timeline.entries)} entries</span>"
        "</div></header><section><h2>Clock alignment</h2>"
        f"<p><strong>{escape(_axis_title(timeline))}</strong></p>"
    ]
    if timeline.clock is not None:
        parts.append(
            f"<p>Nominal positions from <code>{_utc(timeline.origin)} P UTC</code>; {_ORDER_NOTE}</p>"
        )
        if timeline.sampled:
            parts.append(f'<p class="muted">{_DRIFT_NOTE}</p>')
    elif timeline.calibration:
        parts.append(
            f'<p class="warn">Calibration unavailable: {escape(timeline.calibration)}.</p>'
        )
    parts.extend((
        "</section><section><h2>Stage timeline</h2>",
        _html_timeline(timeline),
        '</section><section><h2>Stream evidence</h2><div class="cards">',
    ))
    summaries = []
    for role, group in timeline.lanes.items():
        warning = _role_warning(role, group)
        if warning:
            parts.append(f'<article class="{role}"><p class="warn">{escape(warning)}</p></article>')
        for lane in group:
            title = f'<h3 class="role">{escape(lane.label)}</h3>'
            parts.append(
                f'<article class="{role}">{title}<p>RID: <code>{escape(display(lane.rid))}</code></p>'
            )
            if lane.rows:
                parts.append(f"<p>First entry: <code>{_utc(lane.rows[0][0])} local UTC</code></p>")
            if lane.issues:
                parts.append(f'<p class="warn">Evidence: {escape("; ".join(lane.issues))}</p>')
            parts.append("</article>")
            if lane.trace.metrics:
                summaries.append(f'<article class="{role}">{title}')
                for heading, values in lane.trace.metrics.items():
                    summaries.append(f"<h4>{escape(heading.upper())}</h4><dl>")
                    for name, value in _metric_values(values):
                        summaries.append(
                            f"<div><dt>{escape(name)}</dt><dd><code>{escape(value)}</code></dd></div>"
                        )
                    summaries.append("</dl>")
                summaries.append("</article>")
    parts.append("</div></section>")
    if summaries:
        parts.append('<section><h2>Recorded summaries</h2><div class="cards">')
        parts.extend(summaries)
        parts.append("</div></section>")
    parts.append("</main></body></html>\n")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    listing = modes.add_parser("list", help="list rooms and lifecycle coverage")
    listing.add_argument("--status", choices=("complete", "partial"))
    detail = modes.add_parser("show", help="show the evidence for one room")
    detail.add_argument("room", help="exact bootstrap room ID")
    detail.add_argument(
        "--html",
        type=Path,
        metavar="PATH",
        help="also write a standalone HTML timeline to a new file (never overwrite)",
    )
    detail.add_argument(
        "--decode-clock-ns",
        nargs=2,
        type=int,
        metavar=("P_MINUS_D", "ERROR"),
        help="override bootstrap calibration with a measured P-minus-D offset and "
        "nonnegative error bound in ns for this request; requires one stream per role",
    )
    for sub in (listing, detail):
        sub.add_argument(
            "--color",
            choices=("auto", "always", "never"),
            default="auto",
            help="color terminal output (default: auto; respects NO_COLOR)",
        )
        sub.add_argument(
            "--source",
            choices=("merged", "finished", "transition"),
            default="merged",
            help="scheduler timeline evidence: merge both sources (default), "
            "use only finished stage_history, or use only live transitions",
        )
        for role in ROLES:
            sub.add_argument(
                f"--{role}",
                nargs="+",
                action="append",
                default=[],
                metavar="LOG",
                help="one or more log files (.gz supported); repeatable",
            )
    args = parser.parse_args()
    palette = Palette(args.color)
    if (
        args.mode == "show"
        and args.decode_clock_ns is not None
        and args.decode_clock_ns[1] < 0
    ):
        parser.error("clock error bound must be nonnegative")
    files = [
        (role, path)
        for role in ROLES
        for path in dict.fromkeys(
            Path(p) for group in getattr(args, role) for p in group
        )
    ]
    if not files:
        parser.error("supply --prefill and/or --decode log files")
    target = getattr(args, "room", None)
    try:
        rooms = load(files, target, args.source)
        if target is not None:
            if target not in rooms:
                parser.exit(
                    1, f"Room {display(target)} not found in the supplied files.\n"
                )
            timeline = _timeline(rooms[target], args.decode_clock_ns)
            show(target, timeline, palette)
            if args.html is not None:
                report = _html_report(target, timeline, args.source)
                try:
                    with args.html.open("x", encoding="utf-8") as output:
                        output.write(report)
                except FileExistsError:
                    parser.exit(
                        2, f"HTML output already exists: {args.html}. Choose a new path.\n"
                    )
                except OSError as exc:
                    parser.exit(2, f"Cannot write HTML output {args.html}: {exc}\n")
        else:
            print(
                palette.paint(f"{'BOOTSTRAP ROOM':>21}  {'COVERAGE':9}", "1")
                + "  "
                + palette.role("prefill", f"{'PREFILL (last)':26}")
                + "  "
                + palette.role("decode", "DECODE (last)")
            )
            for room in sorted(rooms, key=int):
                status, (p, d) = describe(_lanes(rooms[room]))
                if not args.status or status == args.status:
                    print(
                        f"{room:>21}  {palette.state(status, 9)}  {palette.state(p, 26)}  {palette.state(d)}"
                    )
    except (OSError, EOFError) as exc:
        parser.exit(2, f"Log read failed: {exc}\n")


if __name__ == "__main__":
    main()
