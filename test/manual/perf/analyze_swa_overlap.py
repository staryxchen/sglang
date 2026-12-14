"""Read-only nsys SQLite analysis of GPU gaps and scheduler CUDA waits."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def intersection(a, b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] <= b[j][1]:
            i += 1
        else:
            j += 1
    return total


def analyze(path, threshold_ms):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        names = dict(conn.execute("SELECT id, value FROM StringIds"))
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        activities = defaultdict(list)
        process_devices = defaultdict(set)
        for table in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
            if table not in tables:
                continue
            extra = "demangledName" if table.endswith("KERNEL") else "bytes"
            query = f"SELECT start,end,deviceId,globalPid,{extra} FROM {table}"
            for start, end, device, pid, extra_value in conn.execute(query):
                label = names.get(extra_value, "kernel") if table.endswith("KERNEL") else f"{table.rsplit('_', 1)[-1]} {extra_value}B"
                activities[device].append((start, end, label))
                process_devices[pid >> 24].add(device)
        runtime = defaultdict(list)
        for start, end, tid, name in conn.execute("SELECT start,end,globalTid,nameId FROM CUPTI_ACTIVITY_KIND_RUNTIME"):
            if tid is not None:
                runtime[tid].append((start, end, names[name]))
        for records in runtime.values():
            records.sort()
        devices = []
        for device, records in sorted(activities.items()):
            records.sort()
            lo = min(row[0] for row in records)
            hi = max(row[1] for row in records)
            busy = union((row[0], row[1]) for row in records)
            gaps = [(busy[i][1], busy[i + 1][0]) for i in range(len(busy) - 1)]
            scheduler_tids = [tid for tid in runtime if device in process_devices[tid >> 24] and (tid & ((1 << 24) - 1)) == ((tid >> 24) & ((1 << 24) - 1))]
            scheduler_api = sorted(row for tid in scheduler_tids for row in runtime[tid])
            api_summary = defaultdict(lambda: [0, 0, 0])
            waits = []
            long_waits = []
            for start, end, name in scheduler_api:
                if "Synchronize" not in name and "Memcpy" not in name:
                    continue
                clipped = (max(lo, start), min(hi, end))
                if clipped[1] <= clipped[0]:
                    continue
                stats = api_summary[name]
                stats[0] += 1
                stats[1] += clipped[1] - clipped[0]
                stats[2] = max(stats[2], clipped[1] - clipped[0])
                if "Synchronize" in name:
                    waits.append(clipped)
                if end - start >= threshold_ms * 1e6:
                    long_waits.append({"api": name, "start_s": start / 1e9, "duration_ms": (end - start) / 1e6, "idle_overlap_ms": intersection(gaps, [clipped]) / 1e6})
            top_gaps = []
            ends = sorted(records, key=lambda row: row[1])
            for start, end in sorted(gaps, key=lambda row: row[1] - row[0], reverse=True)[:20]:
                before = next((row for row in reversed(ends) if row[1] <= start), None)
                after = next((row for row in records if row[0] >= end), None)
                nearby = [{"api": name, "start_s": a / 1e9, "duration_ms": (b - a) / 1e6} for a, b, name in scheduler_api if b > start and a < end and (b - a > 100000 or "Synchronize" in name)][:12]
                osrt = []
                if "OSRT_API" in tables:
                    for tid in scheduler_tids:
                        rows = conn.execute(
                            "SELECT start,end,nameId,callchainId FROM OSRT_API "
                            "WHERE globalTid=? AND start<? AND end>? AND end-start>=200000",
                            (tid, end, start),
                        )
                        for a, b, name, chain in rows:
                            frames = []
                            if chain and "OSRT_CALLCHAINS" in tables:
                                frames = [{"symbol": names.get(symbol), "module": names.get(module), "unresolved": bool(unresolved)} for symbol, module, unresolved in conn.execute(
                                    "SELECT symbol,module,unresolved FROM OSRT_CALLCHAINS WHERE id=? ORDER BY stackDepth LIMIT 8",
                                    (chain,),
                                )]
                            osrt.append({"api": names[name], "start_s": a / 1e9, "duration_ms": (b - a) / 1e6, "gap_overlap_ms": (min(b, end) - max(a, start)) / 1e6, "stack": frames})
                top_gaps.append({"start_s": start / 1e9, "end_s": end / 1e9, "duration_ms": (end - start) / 1e6, "before": before[2] if before else None, "after": after[2] if after else None, "overlapping_scheduler_api": nearby, "overlapping_osrt": sorted(osrt, key=lambda row: row["start_s"])})
            idle = sum(end - start for start, end in gaps)
            devices.append({"device": device, "window_start_s": lo / 1e9, "window_end_s": hi / 1e9, "window_s": (hi - lo) / 1e9, "busy_percent": 100 * (1 - idle / (hi - lo)), "idle_s": idle / 1e9, "idle_ge_1ms_s": sum(b - a for a, b in gaps if b - a >= 1000000) / 1e9, "scheduler_tids": scheduler_tids, "sync_idle_overlap_ms": intersection(gaps, union(waits)) / 1e6, "scheduler_api": {name: {"count": values[0], "sum_ms": values[1] / 1e6, "max_ms": values[2] / 1e6} for name, values in sorted(api_summary.items())}, "long_waits": long_waits, "largest_gaps": top_gaps})
    return {"source": str(Path(path).resolve()), "scope": "Per-device first-to-last activity, kernel/copy/memset union; scheduler main thread only. API waits are not GPU idle. Time overlap alone is not causal evidence.", "devices": devices}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", nargs="+")
    parser.add_argument("--long-wait-ms", type=float, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    assert union([(1, 3), (2, 5), (8, 9)]) == [(1, 5), (8, 9)]
    assert intersection([(1, 5), (8, 9)], [(2, 4), (6, 10)]) == 3
    results = [analyze(path, args.long_wait_ms) for path in args.sqlite]
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(result["source"])
        for gpu in result["devices"]:
            print(f"GPU{gpu['device']} window={gpu['window_s']:.3f}s busy={gpu['busy_percent']:.2f}% idle={gpu['idle_s']:.4f}s sync_idle={gpu['sync_idle_overlap_ms']:.2f}ms long_waits={len(gpu['long_waits'])}")
        if result["devices"]:
            print(json.dumps({key: result['devices'][0][key] for key in ('scheduler_api', 'long_waits', 'largest_gaps')}, indent=2))


if __name__ == "__main__":
    main()
