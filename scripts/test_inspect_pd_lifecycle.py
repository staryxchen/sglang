import json
import subprocess
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path

INSPECTOR = Path(__file__).with_name("inspect_pd_lifecycle.py")


class TimelineReport(HTMLParser):
    """Read stage rows and decoded text without depending on the report's styling."""

    def __init__(self, path):
        super().__init__()
        self.rows = []
        self.text = []
        self.row_text = None
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            fields = dict(attrs)
            if "data-role" in fields:
                self.row_text = []
                self.rows.append((fields, self.row_text))

    def handle_data(self, data):
        self.text.append(data)
        if self.row_text is not None:
            self.row_text.append(data)

    def handle_endtag(self, tag):
        if tag == "tr":
            self.row_text = None


class ClockAlignmentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.events = {}
        self.scheduler = {}
        self.sample = {
            "bootstrap_addr": "[::1]:8998",
            "clock_id": "prefill-clock",
            "wall_minus_mono_ns": 80_000_000_000,
            "offset_ns": -395_000_000,
            "error_ns": 500_000,
            "sampled_at_ns": 100_400_000_000,
        }
        for role, start, duration in (
            ("prefill", 100_000, 20),
            ("decode", 100_400, 12),
        ):
            history = [
                {"stage": stage, "timestamp_ns": ms * 1_000_000}
                for stage, ms in (("prepare", start), ("finished", start + duration))
            ]
            scheduler = self.scheduler[role] = {"stage_history": history}
            self.events[role] = [
                {
                    "event": "request.finished",
                    "rid": role,
                    "lifecycle": {"bootstrap_room": 1, "scheduler": scheduler},
                }
            ]
            for i, row in enumerate(history):
                self.events[role].append(
                    {
                        "event": "request.transition",
                        "rid": role,
                        "bootstrap_room": 1,
                        "to": row["stage"],
                        "from": "prepare" if i else None,
                        "timestamp_ns": row["timestamp_ns"],
                        "prev_ms": duration if i else 0,
                    }
                )

    def add_clock(self, prefill, decode):
        prefill.update(
            {
                name: self.sample[name]
                for name in ("bootstrap_addr", "clock_id", "wall_minus_mono_ns")
            }
        )
        decode["bootstrap_addr"] = self.sample["bootstrap_addr"]
        decode["prefill_clock"] = self.sample.copy()

    def show_command(self, *args):
        cmd = [sys.executable, str(INSPECTOR), "show", "1", "--color", "never"]
        for role, events in self.events.items():
            path = self.directory / role
            path.write_text("".join(json.dumps(e) + "\n" for e in events))
            cmd.extend(["--" + role, str(path)])
        return cmd + list(args)

    def show(self, *args):
        return subprocess.check_output(self.show_command(*args), text=True)

    def assert_html_stages(self, report, expected):
        self.assertEqual(len(report.rows), len(expected))
        for (attrs, text), (role, stage, start_ms, duration_ms) in zip(
            report.rows, expected
        ):
            with self.subTest(role=role, stage=stage, start_ms=start_ms):
                self.assertIn(stage, text)
                self.assertEqual(attrs["data-role"], role)
                self.assertEqual(int(attrs["data-start-ns"]), start_ms * 1_000_000)
                if duration_ms is None:
                    self.assertNotIn("data-duration-ns", attrs)
                else:
                    self.assertEqual(
                        int(attrs["data-duration-ns"]), duration_ms * 1_000_000
                    )

    def table(self, text):
        lines = text.splitlines()
        headers = [
            i for i, line in enumerate(lines) if line.lstrip().startswith("role ")
        ]
        self.assertEqual(len(headers), 1, "expected one combined scheduler table")
        header = lines[headers[0]]
        rows = []
        for line in lines[headers[0] + 1 :]:
            if not line.strip():
                break
            rows.append(line)
        return header, rows

    def assert_placement(self, text, positions):
        header, rows = self.table(text)
        spans = [row.split()[:3] for row in rows if row.endswith("  prepare")]
        self.assertEqual(
            [(role, float(start), float(elapsed)) for role, start, elapsed in spans],
            list(zip(("PREFILL", "DECODE"), positions, (20, 12))),
        )
        self.assertIn("00:01:40.400000000 local UTC", text)
        if "UNALIGNED" in text:
            self.assertIn("stream-relative order", text)
            self.assertIn("stream ms", header)
            self.assertNotIn("interval", header)
            self.assertTrue(all(len(row.split()) == 4 for row in rows))

    def test_embedded_sample_places_decode_on_prefill_axis(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        for source in ("merged", "finished", "transition"):
            with self.subTest(source=source):
                text = self.show("--source", source)
                self.assertIn("SHARED AXIS (bootstrap [::1]:8998", text)
                self.assertIn("D UTC + -395000000 ns, +/- 500000 ns", text)
                self.assertIn("bound is for the sample only", text)
                self.assert_placement(text, [0, 5])
                header, rows = self.table(text)
                self.assertEqual(
                    [(row.split()[0], row.split()[1], row.split()[-1]) for row in rows],
                    [
                        ("PREFILL", "0.000", "prepare"),
                        ("DECODE", "5.000", "prepare"),
                        ("DECODE", "17.000", "finished"),
                        ("PREFILL", "20.000", "finished"),
                    ],
                )
                bar = header.index("interval")
                self.assertEqual(rows[0][bar : bar + 28], "=" * 28)
                self.assertEqual(rows[1][bar : bar + 28], " " * 7 + "=" * 17 + " " * 4)

    def test_interleaving_preserves_reentry_ties_and_stream_local_gaps(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        history = self.scheduler["prefill"]["stage_history"]
        history[1:1] = [
            {
                "stage": stage,
                "timestamp_ns": history[0]["timestamp_ns"] + ms * 1_000_000,
            }
            for ms, stage in (
                (5, "waiting_queue"),
                (8, "prefill_forward"),
                (10, "waiting_queue"),
                (10, "prefill_forward"),
            )
        ]
        # The live terminal transition still claims its predecessor was prepare.
        _, rows = self.table(self.show())
        self.assertEqual(
            [row.split()[:3] + row.split()[4:] for row in rows],
            [
                ["PREFILL", "0.000", "5.000", "prepare"],
                ["PREFILL", "5.000", "3.000", "waiting_queue"],
                ["DECODE", "5.000", "12.000", "prepare"],
                ["PREFILL", "8.000", "2.000", "prefill_forward"],
                ["PREFILL", "10.000", "0.000", "waiting_queue"],
                ["PREFILL", "10.000", "-", "prefill_forward"],
                ["DECODE", "17.000", "-", "finished"],
                ["PREFILL", "20.000", "-", "finished", "[gap", "before", "entry]"],
            ],
        )

    def test_late_transition_sample_can_align_finished_only_stages(self):
        self.add_clock(self.events["prefill"][-1], self.events["decode"][-1])
        self.assert_placement(self.show("--source", "finished"), [0, 5])
        for events in self.events.values():
            del events[0]  # No completion summaries at all (e.g. worker log only).
        self.assert_placement(self.show("--source", "transition"), [0, 5])

    def test_manual_override_and_legacy_logs(self):
        text = self.show()
        self.assertIn("UNALIGNED", text)
        self.assert_placement(text, [0, 0])
        for embedded in (False, True):
            if embedded:
                self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
            text = self.show("--decode-clock-ns", "-390000000", "17")
            self.assertIn("SHARED AXIS (user calibration)", text)
            self.assert_placement(text, [0, 10])

    def test_untrusted_or_stale_sample_keeps_local_axes(self):
        for key, value, why in (
            ("clock_id", "other-node", "scheduler clock does not match"),
            ("wall_minus_mono_ns", 80_001_000_001, "anchor missing or inconsistent"),
            ("bootstrap_addr", "other:8998", "address does not match"),
            ("bootstrap_addr", "no-port", "invalid prefill_clock"),
            ("offset_ns", True, "invalid prefill_clock"),
            ("error_ns", -1, "invalid prefill_clock"),
            ("error_ns", 50_000_001, "invalid prefill_clock"),
            # Near enough to the first stage, but >30 s from the last.
            ("sampled_at_ns", 70_400_000_000, "more than 30 s"),
            ("sampled_at_ns", 131_000_000_000, "more than 30 s"),
        ):
            with self.subTest(key=key, value=value):
                self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
                self.scheduler["decode"]["prefill_clock"][key] = value
                text = self.show()
                self.assertIn("UNALIGNED", text)
                self.assertIn(why, text)
                self.assert_placement(text, [0, 0])

    def test_conflicting_evidence_from_unselected_source(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        self.events["decode"][-1]["prefill_clock"] = dict(self.sample, offset_ns=99)
        text = self.show("--source", "finished")
        self.assertIn("conflicting prefill_clock", text)
        self.assert_placement(text, [0, 0])

    def test_matching_address_does_not_prove_scheduler_clock_domain(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        del self.scheduler["prefill"]["clock_id"]
        text = self.show()
        self.assertIn("prefill scheduler clock does not match", text)
        self.assert_placement(text, [0, 0])

    def test_multiple_rids_do_not_share_an_axis(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        other = {
            "stage_history": [
                {"stage": "prepare", "timestamp_ns": 125_000_000_000},
                {"stage": "aborted", "timestamp_ns": 125_003_000_000},
            ]
        }
        self.events["prefill"].append(
            {
                "event": "request.finished",
                "rid": "retry",
                "lifecycle": {"bootstrap_room": 1, "scheduler": other},
            }
        )
        text = self.show()
        self.assertIn("multiple RIDs", text)
        self.assertIn("UNALIGNED", text)
        self.assertIn("PREFILL#1  RID  prefill", text)
        self.assertIn("PREFILL#2  RID  retry", text)
        _, rows = self.table(text)
        self.assertEqual(
            [row.split() for row in rows],
            [
                ["PREFILL#1", "0.000", "20.000", "prepare"],
                ["PREFILL#2", "0.000", "3.000", "prepare"],
                ["DECODE", "0.000", "12.000", "prepare"],
                ["PREFILL#2", "3.000", "-", "aborted"],
                ["DECODE", "12.000", "-", "finished"],
                ["PREFILL#1", "20.000", "-", "finished"],
            ],
        )

    def test_html_preserves_aligned_order_source_and_escaped_detail(self):
        self.add_clock(self.scheduler["prefill"], self.scheduler["decode"])
        rid = 'rid<injected-rid title="raw">&'
        stage = "queue<injected-stage>"
        for event in self.events["prefill"]:
            event["rid"] = rid
        self.scheduler["prefill"]["stage_history"].insert(
            1, {"stage": stage, "timestamp_ns": 100_005_000_000}
        )
        self.events["prefill"][0]["lifecycle"]["api"] = {
            "<injected-key>": "<injected-value>"
        }
        self.events["decode"].append(
            dict(
                self.events["decode"][1],
                to="transition_only",
                timestamp_ns=100_406_000_000,
            )
        )
        path = self.directory / "timeline.html"
        plain = self.show("--source", "finished")
        self.assertEqual(self.show("--source", "finished", "--html", path), plain)
        report = TimelineReport(path)
        self.assert_html_stages(
            report,
            [
                ("prefill", "prepare", 0, 5),
                ("prefill", stage, 5, 15),
                ("decode", "prepare", 5, 12),
                ("decode", "finished", 17, None),
                ("prefill", "finished", 20, None),
            ],
        )
        self.assertIn("00:01:40.400000000", " ".join(report.rows[2][1]))
        text = " ".join(report.text)
        for value in (
            rid,
            "<injected-key>",
            "<injected-value>",
            "[::1]:8998",
            "-395000000",
            "500000",
            "SHARED AXIS",
        ):
            self.assertIn(value, text)
        self.assertNotIn("transition_only", text)
        self.assertNotIn("<injected-", path.read_text(encoding="utf-8"))

    def test_html_unaligned_gap_never_infers_a_duration(self):
        self.events["prefill"][-1]["from"] = "unseen_predecessor"
        path = self.directory / "unaligned.html"
        self.show("--html", path)
        report = TimelineReport(path)
        self.assert_html_stages(
            report,
            [
                ("prefill", "prepare", 0, None),
                ("decode", "prepare", 0, 12),
                ("decode", "finished", 12, None),
                ("prefill", "finished", 20, None),
            ],
        )
        text = " ".join(report.text)
        for value in (
            "UNALIGNED",
            "no decode bootstrap sample",
            "broken transition chain",
        ):
            self.assertIn(value, text)
        self.assertIn("gap", " ".join(report.rows[-1][1]).lower())

    def test_html_refuses_to_overwrite_input_log(self):
        log = self.directory / "prefill"
        cmd = self.show_command("--html", log)
        before = log.read_bytes()
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(str(log), result.stderr)
        self.assertEqual(log.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
