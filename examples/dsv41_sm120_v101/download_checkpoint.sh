#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: $0 /absolute/path/to/checkpoint" >&2; exit 2; fi
mkdir -p -- "$1"
TASK_MODEL_DIR="$(cd -- "$1" && pwd)"
exec docker run --rm --network host -v "$TASK_MODEL_DIR:/checkpoint" --entrypoint hf "${DSV41_IMAGE:-dsv41-flash-sm120:v101-standalone-20261027}" download deepseek-ai/DeepSeek-V4.1-Flash --revision dba1be0a40aa45a94ad051997016db3960a90277 --local-dir /checkpoint
