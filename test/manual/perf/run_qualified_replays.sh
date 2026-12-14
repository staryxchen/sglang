#!/usr/bin/env bash
set -euo pipefail
umask 077

EVIDENCE_DIR="${1:?missing qualified evidence directory}"
[[ "$EVIDENCE_DIR" == /cfs/leolingli/glm53/113001/logs/* && -d "$EVIDENCE_DIR" ]] || exit 2
RUN_DIR="$EVIDENCE_DIR/recorded_replays"
mkdir -p "$RUN_DIR"
exec 9>"$RUN_DIR/chain.lock"
flock -n 9 || exit 3
[[ ! -e "$RUN_DIR/started" ]] || exit 4

python3 - "$EVIDENCE_DIR" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
steps = json.loads((root / "scheduler_steps.json").read_text())
bench = json.loads((root / "results_l2_c32/l2_share_0_1.json").read_text())
if not bench.get("valid") or bench.get("stage") != "complete" or bench.get("errors"):
    raise SystemExit("Benchmark did not validate; recorded replay is forbidden")
if not steps.get("sufficient_evidence") or len(steps.get("devices", [])) != 8:
    raise SystemExit("Insufficient GPU step evidence; recorded replay is forbidden")
for gpu in steps["devices"]:
    if (len(gpu["boundaries"]) < 5
            or gpu["get_next_overlapped_count"] != len(gpu["boundaries"])
            or gpu["gap_max_ms"] > 3
            or gpu["boundary_gap_percent"] > 0.3):
        raise SystemExit("GPU step overlap qualification failed")
(root / "recorded_replays/qualification.json").write_text(json.dumps({
    "qualified": True, "scope": "Near-zero inter-step gaps, not zero kernel-internal gaps",
    "source": steps["source"], "devices": [{k: gpu[k] for k in (
        "device", "gap_mean_ms", "gap_max_ms", "boundary_gap_percent", "get_next_overlapped_count"
    )} for gpu in steps["devices"]],
}, indent=2) + "\n")
PY

export ROUTER_URL=http://10.101.2.220:31001
export REPLAY_ROOT=/data0/leolingli/replay-runs
export MAX_INFLIGHT=32 PACING=max SPEED=1 WARMUP=pre START_OFFSET_S=20
export TIMEOUT_S=1200 DRAIN_S=300 LIMIT=0 MAX_TOKENS_CAP=0 REQUIRE_USAGE=1
export ALLOW_INTERNAL=0
SCRIPT_DIR=/cfs/leolingli/benchmark/recorded_traffic_replay
RECORD=/cfs/leolingli/records/rec_20261112_071431_shadow_261514
TAG="$(date +%Y%m%d_%H%M%S)_$$"
printf '%s\n' "$$" > "$RUN_DIR/chain.pid"
printf '%s\n' "$TAG" > "$RUN_DIR/started"

finish() {
    local status=$?
    printf '%s\n' "$status" > "$RUN_DIR/chain.exit_code"
    date -Is > "$RUN_DIR/finished_at"
}
trap finish EXIT

run_stage() {
    local stage="$1" script="$2" duration="$3"
    local name="${stage}_${TAG}"
    local status
    export REPLAY_CONTAINER="leolingli-${name}"
    printf '%s\n' "$REPLAY_ROOT/results/$name" > "$RUN_DIR/$stage.result_path"
    date -Is > "$RUN_DIR/$stage.started_at"
    set +e
    DURATION_S="$duration" bash "$SCRIPT_DIR/$script" run "$RECORD" "$name" > "$RUN_DIR/$stage.console.log" 2>&1
    status=$?
    set -e
    printf '%s\n' "$status" > "$RUN_DIR/$stage.exit_code"
    date -Is > "$RUN_DIR/$stage.finished_at"
    if (( status != 0 )); then
        printf 'Replay %s failed with exit code %s; later stages are not started.\n' "$stage" "$status" >&2
        return "$status"
    fi
    python3 - "$REPLAY_ROOT/results/$name/summary.json" "$RUN_DIR/$stage.summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
if not summary.get("issued", 0) or summary.get("errors"):
    raise SystemExit("Replay summary did not validate")
keys = ("issued", "ok", "errors", "duration_s", "stop_reason", "throughput", "tokens", "ttft", "tpot", "latency")
result = {key: summary[key] for key in keys if key in summary}
result["full_summary_path"] = sys.argv[1]
Path(sys.argv[2]).write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
PY
}

run_stage replay20m start_replay.sh 1200
run_stage replay4h start_replay_4h.sh 14400
