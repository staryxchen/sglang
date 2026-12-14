"""Actual request schema and production work wire; CPU-only, no model claims."""

import argparse
import datetime
import gc
import json
import pickle
import socket
import statistics
import time
from array import array
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.mm_utils import ShmPointerMMData, compact_mm_input_ids
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import broadcast_pyobj


def make_request(index, length, kind, compact, feature=None):
    ids = [i % 120000 for i in range(length)]
    primary = array("q", ids)
    mm = None
    if kind != "text":
        mm = MultimodalProcessorOutput(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.IMAGE,
                    offsets=[(2, 5)],
                    feature=feature,
                    hash=123,
                    pad_value=-99,
                    model_specific_data={"n_vit_h": 1, "n_vit_w": 2},
                )
            ],
            input_ids=ids if kind != "distinct" else ids.copy(),
            padded_input_ids=(
                ids[:2] + [-99] * 4 + ids[6:] if kind == "padded" else None
            ),
        )
        if compact:
            mm = compact_mm_input_ids(mm, primary, ids)
    return TokenizedGenerateReqInput(
        rid=f"probe-{index}",
        input_text="",
        input_ids=primary,
        input_embeds=None,
        mm_inputs=mm,
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        bootstrap_room=index,
        http_worker_ipc=f"worker-{index % 2}",
        cache_salt="probe",
    )


def verify(answer, length, count, kind, compact):
    assert len(answer) == count + 1
    assert isinstance(answer[-1], AbortReq) and answer[-1].rid == "abort"
    for index, req in enumerate(answer[:-1]):
        assert req.rid == f"probe-{index}"
        assert len(req.input_ids) == length
        assert req.input_ids[:8] == array("q", range(8))
        assert req.input_ids[-1] == (length - 1) % 120000
        assert req.http_worker_ipc == f"worker-{index % 2}"
        assert req.cache_salt == "probe"
        if kind == "text":
            assert req.mm_inputs is None
            continue
        mm = req.mm_inputs
        assert list(mm.input_ids[:8]) == list(range(8))
        assert isinstance(mm.input_ids, array if compact else list)
        if compact and kind != "distinct":
            assert mm.input_ids is req.input_ids
        if kind == "padded":
            assert list(mm.padded_input_ids[2:6]) == [-99] * 4
        assert mm.mm_items[0].hash == 123


def regression(rank):
    pointer = (
        ShmPointerMMData(torch.ones(2, 3), precomputed_hash=123) if rank == 0 else None
    )
    requests = (
        [make_request(i, 4096, "alias", True, pointer) for i in range(2)]
        if rank == 0
        else None
    )
    cases = []
    for frame_bytes in (False, True):
        payload = (
            [
                requests[0],
                BatchTokenizedGenerateReqInput(batch=[requests[1]]),
                AbortReq(rid="abort"),
            ]
            if rank == 0
            else None
        )
        if frame_bytes and rank == 0:
            payload = [
                pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL) for req in payload
            ]
        answer = (
            broadcast_pyobj(payload, rank, dist.group.WORLD, src=0, frame_bytes=True)
            if frame_bytes and rank == 0
            else broadcast_pyobj(payload, rank, dist.group.WORLD, src=0)
        )
        flattened = [answer[0], answer[1].batch[0], answer[2]]
        verify(flattened, 4096, 2, "alias", True)
        features = {}
        for req in flattened[:-1]:
            feature = req.mm_inputs.mm_items[0].feature
            if id(feature) not in features:
                features[id(feature)] = (
                    pickle.loads(pickle.dumps(feature))
                    if feature.tensor is None
                    else feature
                )
        # Every rank must open the feature before any rank unlinks it.
        dist.barrier()
        for feature in features.values():
            owned = feature.materialize()
            assert torch.equal(owned, torch.ones(2, 3))
            owned[0, 0] = rank + 2
        assert all(req.input_ids[2] == 2 for req in flattened[:-1])
        dist.barrier()
        if rank == 0 and not frame_bytes:
            pointer.close_and_unlink()
            pointer = ShmPointerMMData(torch.ones(2, 3), precomputed_hash=123)
            for req in requests:
                req.mm_inputs.mm_items[0].feature = pointer
        dist.barrier()
        cases.append(
            f"{'raw' if frame_bytes else 'object'}: mixed batch/control, SHM open-before-unlink, private writes"
        )
    if rank == 0:
        pointer.close_and_unlink()
    for _step in range(32):
        calls = []
        original = dist.broadcast

        def counted(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)

        dist.broadcast = counted
        try:
            answer = (
                broadcast_pyobj([], rank, dist.group.WORLD, src=0, frame_bytes=True)
                if rank == 0
                else broadcast_pyobj(None, rank, dist.group.WORLD, src=0)
            )
        finally:
            dist.broadcast = original
        assert answer == [] and len(calls) == 1
    cases.append("32 empty-work broadcasts: exactly one collective per step")
    return cases


def worker(rank, port, output, iterations):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        cases = regression(rank)
        rows = []
        for kind in ("text", "alias", "distinct", "padded"):
            for phase, compact in (("A1", False), ("B", True), ("A2", False)):
                length, count = 150000, 6
                send_ms = pack_ms = None
                frames = None
                if rank == 0:
                    start = time.perf_counter_ns()
                    payload = [
                        make_request(i, length, kind, compact) for i in range(count)
                    ]
                    send_ms = (time.perf_counter_ns() - start) / 1e6
                    payload.append(AbortReq(rid="abort"))
                    start = time.perf_counter_ns()
                    frames = [
                        pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL)
                        for req in payload
                    ]
                    pack_ms = (time.perf_counter_ns() - start) / 1e6
                    del payload
                for step in range(iterations + 5):
                    gc.collect()
                    dist.barrier()
                    broadcasts, loads = [], []
                    original_broadcast = dist.broadcast
                    original_loads = pickle.loads

                    def timed_broadcast(*args, **kwargs):
                        start = time.perf_counter_ns()
                        result = original_broadcast(*args, **kwargs)
                        broadcasts.append((time.perf_counter_ns() - start) / 1e6)
                        return result

                    def timed_loads(*args, **kwargs):
                        start = time.perf_counter_ns()
                        result = original_loads(*args, **kwargs)
                        loads.append((time.perf_counter_ns() - start) / 1e6)
                        return result

                    dist.broadcast, pickle.loads = timed_broadcast, timed_loads
                    start = time.perf_counter_ns()
                    try:
                        answer = (
                            broadcast_pyobj(
                                frames,
                                rank,
                                dist.group.WORLD,
                                src=0,
                                frame_bytes=True,
                            )
                            if rank == 0
                            else broadcast_pyobj(
                                None,
                                rank,
                                dist.group.WORLD,
                                src=0,
                            )
                        )
                    finally:
                        dist.broadcast, pickle.loads = (
                            original_broadcast,
                            original_loads,
                        )
                    end = time.perf_counter_ns()
                    dist.barrier()
                    verify(answer, length, count, kind, compact)
                    del answer
                    if step >= 5:
                        rows.append(
                            dict(
                                rank=rank,
                                kind=kind,
                                phase=phase,
                                step=step - 5,
                                start_ns=start,
                                end_ns=end,
                                work_ms=(end - start) / 1e6,
                                header_ms=broadcasts[0],
                                payload_ms=broadcasts[1],
                                loads_ms=sum(loads),
                                visible_load_count=len(loads),
                                frame_bytes=(
                                    sum(map(len, frames)) if rank == 0 else None
                                ),
                                send_build_ms=send_ms,
                                pack_ms=pack_ms,
                            )
                        )
                del frames
        Path(output, f"rank{rank}.json").write_text(
            json.dumps(dict(cases=cases, rows=rows))
        )
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(
        worker, args=(port, str(args.output), args.iterations), nprocs=4, join=True
    )
    ranks = [json.loads((args.output / f"rank{i}.json").read_text()) for i in range(4)]
    summary = []
    for kind in ("text", "alias", "distinct", "padded"):
        for phase in ("A1", "B", "A2"):
            selected = [
                [r for r in rank["rows"] if r["kind"] == kind and r["phase"] == phase]
                for rank in ranks
            ]
            leader = selected[0]
            med = lambda field: statistics.median(r[field] for r in leader)
            envelope = [
                (
                    max(selected[rank][i]["end_ns"] for rank in range(4))
                    - min(selected[rank][i]["start_ns"] for rank in range(4))
                )
                / 1e6
                for i in range(args.iterations)
            ]
            summary.append(
                dict(
                    kind=kind,
                    phase=phase,
                    frame_bytes=leader[0]["frame_bytes"],
                    leader_work_ms=med("work_ms"),
                    header_ms=med("header_ms"),
                    payload_ms=med("payload_ms"),
                    leader_loads_ms=med("loads_ms"),
                    envelope_ms=statistics.median(envelope),
                    rank_loads_ms=[
                        statistics.median(r["loads_ms"] for r in rows)
                        for rows in selected
                    ],
                    send_build_ms=leader[0]["send_build_ms"],
                    pack_ms=leader[0]["pack_ms"],
                )
            )
    result = dict(
        passed=True,
        scope="CPU Gloo on one host; actual SGLang request schema, synthetic IDs; no model server",
        iterations=args.iterations,
        cases=ranks[0]["cases"],
        summary=summary,
        timing="perf_counter_ns shared Linux CLOCK_MONOTONIC; barrier before and after work; timed wrappers add overhead",
    )
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
