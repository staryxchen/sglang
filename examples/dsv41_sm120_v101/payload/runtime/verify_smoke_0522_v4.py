#!/usr/bin/env python3
"""Online topology smoke check; no benchmark or numerical-accuracy claim."""
import argparse
import datetime
import json
from pathlib import Path
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8010")
p.add_argument("--output", type=Path, default=Path("smoke_result.json"))
p.add_argument("--isl", type=int, default=8192)
p.add_argument("--model", default="DeepSeek-V4.1-Flash")
a = p.parse_args()
if a.output.exists():
    raise SystemExit(f"Choose a new output path; already exists: {a.output}")
if a.isl < 1024:
    raise SystemExit("--isl must be >=1024")
def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(a.url.rstrip("/") + path, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}
result = {"time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "scope": "topology/startup/prefill/decode/cache smoke only", "passed": False}
try:
    request("/health")
    info = request("/server_info")
    args = info
    expected = {"tp_size": 4, "pp_size": 2, "attn_cp_size": 4, "ep_size": 4,
                "enable_prefill_cp": True, "cp_strategy": "interleave"}
    result["topology"] = {k: args.get(k) for k in expected}
    assert result["topology"] == expected, result["topology"]
    short = request("/generate", {"text": "Explain in one sentence what a pipeline is.",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 8, "ignore_eos": True}})
    assert short["meta_info"]["completion_tokens"] == 8
    result["short_decode"] = short
    # Derive vocabulary-valid IDs from this server, then repeat to exact token lengths.
    encoded = request("/tokenize", {"model": a.model,
                                     "prompt": "A pipeline passes each intermediate result to the next stage. ",
                                     "add_special_tokens": False})
    ids = encoded["tokens"]
    assert ids and isinstance(ids[0], int), encoded
    tokens = (ids * ((a.isl + len(ids) - 1) // len(ids)))[:a.isl]
    prefix_len = int(a.isl * 0.92)
    def generate(token_ids):
        return request("/generate", {"input_ids": token_ids,
                        "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}})
    prefix = generate(tokens[:prefix_len])
    full = generate(tokens)
    again = generate(tokens)
    for r, length in ((prefix, prefix_len), (full, a.isl), (again, a.isl)):
        assert r["meta_info"]["prompt_tokens"] == length, r
        assert r["meta_info"]["completion_tokens"] == 1, r
    assert full["meta_info"]["cached_tokens"] >= max(1, prefix_len - 256), full
    assert again["meta_info"]["cached_tokens"] >= a.isl - 256, again
    result.update(prefix_len=prefix_len, isl=a.isl, prefix=prefix, full=full, repeat=again, passed=True)
except Exception as e:
    result["error"] = repr(e)
    raise
finally:
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": result["passed"], "output": str(a.output),
                      "scope": result["scope"]}, ensure_ascii=False))
