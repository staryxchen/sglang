"""Sequential prefix-hit TTFT, with first-generated-token and cache evidence.

Uses the same synthetic token range, Ki lengths, prefix ratio and output length
as the inherited throughput workload. Timed requests never overlap. JSON body
construction and prefix/shape warmups happen outside the timed requests.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def sse_events(lines):
    """Parse SSE boundaries independent of HTTP chunk boundaries."""
    data = []
    for line in lines:
        line = line.decode("utf-8").rstrip("\r\n")
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield "\n".join(data)


def generated_token_event(event):
    for choice in event.get("choices", []):
        if choice.get("token_ids"):
            return "token_ids"
        if (choice.get("logprobs") or {}).get("tokens"):
            return "output_logprobs_tokens"
        if choice.get("text"):
            return "nonempty_completion_text"
    return None


def complete(args, prompt):
    payload = {
        "model": args.model, "prompt": prompt, "max_tokens": 1,
        "temperature": 0, "ignore_eos": True, "stream": True,
        "logprobs": 1, "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    wire = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    if args.dp_rank is not None:
        headers["X-Data-Parallel-Rank"] = str(args.dp_rank)
    request = urllib.request.Request(args.base_url + "/v1/completions",
                                     data=wire, headers=headers)
    # Local/LAN inference is measured directly, without workstation proxy policy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    events = []
    first_token = None
    first_event = None
    first_evidence = None
    usage = None
    done = False
    start = time.perf_counter()
    with opener.open(request, timeout=args.timeout) as response:
        for data in sse_events(response):
            elapsed = time.perf_counter() - start
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if first_event is None:
                first_event = elapsed
            evidence = generated_token_event(event)
            if first_token is None and evidence:
                first_token, first_evidence = elapsed, evidence
            if event.get("usage"):
                usage = event["usage"]
            events.append({"arrival_s": elapsed, "event": event})
    duration = time.perf_counter() - start
    if not done or first_token is None or not usage:
        raise RuntimeError(f"Incomplete generation evidence: done={done}, token={first_token}, usage={usage}")
    if usage.get("completion_tokens") != 1 or usage.get("prompt_tokens") != len(prompt):
        raise RuntimeError(f"Unexpected token counts: requested={len(prompt)}, usage={usage}")
    for wrapped in events:
        for choice in wrapped["event"].get("choices", []):
            for value in (choice.get("logprobs") or {}).get("token_logprobs", []):
                if value is not None and not math.isfinite(value):
                    raise RuntimeError("Non-finite output log probability")
    return {"ttft_s": first_token, "first_event_s": first_event,
            "token_evidence": first_evidence, "duration_s": duration,
            "usage": usage, "events": events,
            "prompt_sha256": hashlib.sha256(wire).hexdigest()}


def save(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash")
    parser.add_argument("--lengths-k", nargs="+", type=int, default=[50, 60, 70, 80, 90, 100])
    parser.add_argument("--prefix-ratio", type=float, default=.92)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260924)
    parser.add_argument("--dp-rank", type=int, default=None)
    parser.add_argument("--page-size", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--target-ttft", type=float, default=4.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.prefix_ratio < 1 or args.repeats < 1:
        parser.error("invalid prefix ratio or repeat count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {"started_at": datetime.now(timezone.utc).isoformat(),
              "metadata": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "ttft_definition": "request dispatch to first generated-token SSE event; serialized JSON excluded",
              "sequential": True, "cases": [], "status": "running"}
    save(args.output, result)
    try:
        for k in args.lengths_k:
            length = k * 1024
            prefix_len = int(length * args.prefix_ratio)
            rng = random.Random(args.seed + k)
            prefix = [rng.randint(42, 10000) for _ in range(prefix_len)]
            # Separate random suffixes prevent cache hits on a previous trial.
            prompts = [prefix + [rng.randint(42, 10000) for _ in range(length-prefix_len)]
                       for _ in range(args.repeats + 1)]
            case = {"isl": length, "prefix_len": prefix_len, "suffix_len": length-prefix_len,
                    "prefix_warmup": complete(args, prefix),
                    "shape_warmup": complete(args, prompts[0]), "trials": []}
            result["cases"].append(case)
            for prompt in prompts[1:]:
                sample = complete(args, prompt)
                cached = (sample["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
                sample["cache_valid"] = isinstance(cached, int) and prefix_len - args.page_size <= cached <= prefix_len
                sample["cached_tokens"] = cached
                sample["observed_prefix_ratio"] = cached / length if isinstance(cached, int) else None
                case["trials"].append(sample)
                save(args.output, result)
                if not sample["cache_valid"]:
                    raise RuntimeError(f"{k}K cache hit unproven: cached={cached}, expected [{prefix_len-args.page_size},{prefix_len}]")
            values = [sample["ttft_s"] for sample in case["trials"]]
            case["summary"] = {"min_s": min(values), "median_s": statistics.median(values),
                               "mean_s": statistics.mean(values), "max_s": max(values),
                               "all_trials_below_target": max(values) < args.target_ttft}
            print(json.dumps({"isl_k": k, **case["summary"]}), flush=True)
            save(args.output, result)
        result["status"] = "complete"
        result["passed"] = all(case["summary"]["all_trials_below_target"] for case in result["cases"])
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
        raise
    finally:
        result["updated_at"] = datetime.now(timezone.utc).isoformat()
        save(args.output, result)


if __name__ == "__main__":
    main()
