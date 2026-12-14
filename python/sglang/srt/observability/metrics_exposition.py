"""Fast /metrics rendering for prometheus_client's multiprocess mode.

On every scrape, ``generate_latest(MultiProcessCollector)`` json-parses every
mmap key and validates/escapes every label, which doubles the cost of a
single-process registry like vLLM's. Keys never change, so this renders each
key's ``name{labels} `` line prefix once and only merges values per scrape.
The output matches ``generate_latest`` (text format 0.0.4) up to line order.

Import only after PROMETHEUS_MULTIPROC_DIR is set (prometheus_client reads it
at import time).
"""

import glob
import json
import os
from typing import Collection, Optional

from prometheus_client.mmap_dict import MmapedDict
from prometheus_client.utils import floatToGoString


def _escape(s: str) -> str:
    return s.replace("\\", r"\\").replace("\n", r"\n")


def _escape_label(s: str) -> str:
    return _escape(s).replace('"', r"\"")


def _labels_str(labels: dict) -> str:
    if not labels:
        return ""
    pairs = (f'{k}="{_escape_label(v)}"' for k, v in sorted(labels.items()))
    return "{" + ",".join(pairs) + "}"


def accepts_gzip(accept_encoding: str) -> bool:
    qualities = {}
    for item in accept_encoding.lower().split(","):
        encoding, *parameters = item.split(";")
        quality = 1.0
        for parameter in parameters:
            key, _, value = parameter.strip().partition("=")
            if key.strip() == "q":
                try:
                    quality = float(value)
                except ValueError:
                    quality = 0.0
        qualities[encoding.strip()] = quality if 0.0 <= quality <= 1.0 else 0.0
    return qualities.get("gzip", qualities.get("*", 0.0)) > 0.0


class MultiProcessExposition:
    def __init__(self, path: str):
        self._path = path
        # mmap key (plus pid for per-process gauges) -> rendered series
        self._series = {}

    def _parse(self, typ: str, key: str, pid):
        metric_name, name, labels, help_text = json.loads(key)
        family = metric_name + "_total" if typ == "counter" else metric_name
        header = f"# HELP {family} {_escape(help_text)}\n# TYPE {family} {typ}\n"
        if pid is not None:
            labels["pid"] = pid
        prefix = f"{name}{_labels_str(labels)} "
        if typ == "histogram" and "le" in labels:
            # Buckets are stored per process and non-cumulative.
            le = float(labels.pop("le"))
            count_name = f"{metric_name}_count"
            count_prefix = f"{count_name}{_labels_str(labels)} "
            return metric_name, name, header, prefix, count_name, count_prefix, le
        return metric_name, name, header, prefix, None, None, None

    def render(self, names: Optional[Collection[str]] = None) -> bytes:
        name_set = set(names) if names is not None else None
        if name_set is not None and not name_set:
            return b""

        # metric name -> (header, {prefix: value}, {prefix: timestamp},
        #                 {count prefix: {le: (bucket prefix, value)}})
        metrics = {}
        for path in glob.glob(os.path.join(self._path, "*.db")):
            # {typ}_{pid}.db, or gauge_{mode}_{pid}.db
            typ, *mode, pid = os.path.basename(path)[:-3].split("_")
            mode = mode[0].removeprefix("live") if mode else "sum"
            per_pid = mode == "all"
            try:
                values = MmapedDict.read_all_values_from_file(path)
            except FileNotFoundError:  # live gauges of a process marked dead
                continue
            for key, value, ts, _ in values:
                cache_key = (key, pid) if per_pid else key
                series = self._series.get(cache_key)
                if series is None:
                    series = self._series[cache_key] = self._parse(
                        typ, key, pid if per_pid else None
                    )
                metric_name, sample_name, header, prefix, count_name, count_prefix, le = (
                    series
                )
                if name_set is not None:
                    if le is not None:
                        if sample_name not in name_set and count_name not in name_set:
                            continue
                    elif sample_name not in name_set:
                        continue

                m = metrics.get(metric_name)
                if m is None:
                    m = metrics[metric_name] = (header, {}, {}, {})
                _, samples, stamps, buckets = m

                if le is not None:
                    bucket = buckets.setdefault(count_prefix, {})
                    bucket[le] = (prefix, bucket.get(le, (None, 0.0))[1] + value)
                elif mode == "sum":  # also counters and histogram _sum
                    samples[prefix] = samples.get(prefix, 0.0) + value
                elif mode == "mostrecent":
                    if ts > stamps.get(prefix, 0.0):
                        samples[prefix], stamps[prefix] = value, ts
                elif mode == "min":
                    samples[prefix] = min(samples.get(prefix, value), value)
                elif mode == "max":
                    samples[prefix] = max(samples.get(prefix, value), value)
                else:  # all
                    samples[prefix] = value

        out = []
        for metric_name, (header, samples, _, buckets) in metrics.items():
            emit_buckets = name_set is None or f"{metric_name}_bucket" in name_set
            emit_count = name_set is None or f"{metric_name}_count" in name_set
            lines = []
            lines.extend(f"{p}{floatToGoString(v)}\n" for p, v in samples.items())
            for count_prefix, bucket in buckets.items():
                acc = 0.0
                for _, (prefix, value) in sorted(bucket.items()):
                    acc += value
                    if emit_buckets:
                        lines.append(f"{prefix}{floatToGoString(acc)}\n")
                if emit_count:
                    lines.append(f"{count_prefix}{floatToGoString(acc)}\n")
            if lines or name_set is None:
                out.append(header)
                out.extend(lines)
        return "".join(out).encode()
