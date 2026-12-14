"""Associate scheduler NVTX ranges with actual CUDA kernel execution."""

import argparse
import bisect
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def percentile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values) - 1) * fraction
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def outer_ranges(ranges):
    result = []
    for start, end in sorted(set(ranges), key=lambda row: (row[0], -row[1])):
        if result and start >= result[-1][0] and end <= result[-1][1]:
            continue
        if result and start < result[-1][1]:
            raise ValueError("Overlapping scheduler ranges cannot be assigned safely")
        result.append((start, end))
    return result


def analyze(path):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        conn.execute("PRAGMA query_only=ON")
        names = dict(conn.execute("SELECT id,value FROM StringIds"))
        stages = defaultdict(lambda: defaultdict(list))
        for start, end, tid, text, text_id in conn.execute(
            "SELECT start,end,globalTid,text,textId FROM NVTX_EVENTS WHERE end IS NOT NULL"
        ):
            name = text if text is not None else names.get(text_id)
            if name in ("scheduler.run_batch", "scheduler.get_next_batch_to_run", "scheduler.process_batch_result"):
                stages[tid][name].append((start, end))
        if not stages:
            raise ValueError("Scheduler NVTX ranges are missing; do not infer step boundaries")
        launches = {}
        for table in ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"):
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone()
            if exists:
                for start, tid, correlation in conn.execute(f"SELECT start,globalTid,correlationId FROM {table}"):
                    if tid in stages and correlation is not None:
                        launches[(tid >> 24, correlation)] = (start, tid)
        assigned = defaultdict(lambda: defaultdict(list))
        ranges = {tid: outer_ranges(stage["scheduler.run_batch"]) for tid, stage in stages.items()}
        starts = {tid: [start for start, end in rows] for tid, rows in ranges.items()}
        for start, end, device, stream, pid, correlation in conn.execute(
            "SELECT start,end,deviceId,streamId,globalPid,correlationId FROM CUPTI_ACTIVITY_KIND_KERNEL"
        ):
            launch = launches.get((pid >> 24, correlation))
            if launch is None:
                continue
            timestamp, tid = launch
            index = bisect.bisect_right(starts[tid], timestamp) - 1
            if index >= 0 and timestamp <= ranges[tid][index][1]:
                assigned[(tid, device)][index].append((start, end, stream))
        devices = []
        for (tid, device), batches in sorted(assigned.items(), key=lambda item: item[0][1]):
            duration_by_stream = defaultdict(int)
            for kernels in batches.values():
                for start, end, stream in kernels:
                    duration_by_stream[stream] += end - start
            forward_stream = max(duration_by_stream, key=duration_by_stream.get)
            steps = []
            for index, kernels in sorted(batches.items()):
                forward_kernels = [row for row in kernels if row[2] == forward_stream]
                if not forward_kernels:
                    continue
                gpu_start = min(row[0] for row in forward_kernels)
                gpu_end = max(row[1] for row in forward_kernels)
                cpu_start, cpu_end = ranges[tid][index]
                steps.append({"index": index, "cpu_start_ns": cpu_start, "cpu_end_ns": cpu_end,
                              "gpu_start_ns": gpu_start, "gpu_end_ns": gpu_end,
                              "kernel_count": len(forward_kernels)})
            boundaries = []
            for previous, current in zip(steps, steps[1:]):
                if current["index"] != previous["index"] + 1:
                    continue
                get_next = [row for row in stages[tid]["scheduler.get_next_batch_to_run"]
                            if previous["cpu_end_ns"] <= row[0] < current["cpu_start_ns"]]
                if not get_next:
                    continue
                get_start = min(row[0] for row in get_next)
                get_end = max(row[1] for row in get_next)
                gap = max(0, current["gpu_start_ns"] - previous["gpu_end_ns"])
                overlap = max(0, min(get_end, previous["gpu_end_ns"]) - max(get_start, previous["gpu_start_ns"]))
                boundaries.append({"previous_step": previous["index"], "next_step": current["index"],
                                   "gpu_step_ms": (previous["gpu_end_ns"] - previous["gpu_start_ns"]) / 1e6,
                                   "gpu_boundary_gap_ms": gap / 1e6,
                                   "get_next_start_s": get_start / 1e9, "get_next_end_s": get_end / 1e9,
                                   "previous_gpu_end_s": previous["gpu_end_ns"] / 1e9,
                                   "next_gpu_start_s": current["gpu_start_ns"] / 1e9,
                                   "get_next_duration_ms": (get_end - get_start) / 1e6,
                                   "get_next_gpu_overlap_ms": overlap / 1e6,
                                   "get_next_started_before_gpu_end": get_start < previous["gpu_end_ns"],
                                   "get_next_start_delay_ms": (get_start - previous["gpu_start_ns"]) / 1e6})
            gaps = [row["gpu_boundary_gap_ms"] for row in boundaries]
            gpu_time = sum(row["gpu_step_ms"] for row in boundaries)
            devices.append({"device": device, "scheduler_tid": tid, "forward_stream": forward_stream,
                            "captured_steps": len(steps), "boundaries": boundaries,
                            "gap_mean_ms": sum(gaps) / len(gaps) if gaps else None,
                            "gap_p95_ms": percentile(gaps, 0.95), "gap_max_ms": max(gaps) if gaps else None,
                            "boundary_gap_percent": 100 * sum(gaps) / (gpu_time + sum(gaps)) if gpu_time else None,
                            "get_next_overlapped_count": sum(row["get_next_started_before_gpu_end"] for row in boundaries),
                            "steps": steps})
        if len(devices) != 8 or any(len(row["boundaries"]) < 5 for row in devices):
            sufficient = False
        else:
            sufficient = True
    return {"source": str(Path(path).resolve()), "sufficient_evidence": sufficient,
            "scope": "NVTX run_batch -> process-local CUDA launch correlation -> kernels on dominant-duration stream. CPU get-next start is compared with prior GPU execution. Kernel-internal gaps and restore worker streams are not step boundaries.",
            "devices": devices}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.sqlite)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    for device in result["devices"]:
        print(json.dumps({key: value for key, value in device.items() if key not in ("steps", "boundaries")}))
    print("sufficient_evidence", result["sufficient_evidence"])


if __name__ == "__main__":
    main()
