#!/usr/bin/env bash
set -euo pipefail

# Run inside the NVIDIA delivery container. This launches only prefill;
# use the existing language-only decode and router for DSPARK + Mooncake PD.
# No forward hooks, vendor runtime on PYTHONPATH, installer, or Docker wrapper.
launch_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_file="$(readlink -f -- "${BASH_SOURCE[0]}")"
repo_root="${SGLANG_REPO_ROOT:-$(cd -- "$(dirname -- "$source_file")/../.." && pwd)}"
run_dir="${RUN_DIR:-${launch_dir}/logs/dsv41_native_prefill_$(date +%Y%m%d_%H%M%S)_$$}"
LOG_FILE="${LOG_FILE:-${run_dir}/server.log}"
mkdir -p -- "$run_dir/home/.cache" "$(dirname -- "$LOG_FILE")"

export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas
export PYTHONPATH="/opt/dsv41-triton371:${repo_root}/python"
export SGLANG_DSV41_TORCH_PREFILL_INDEXER=0
export SGLANG_DSV41_PP2_CP4=0
export SGLANG_DSV41_PP1_CP8=1
export SGLANG_DSV41_MULTIMODAL_CP8=1
export SGLANG_PREFILL_COMPACT_MM_IDS="${SGLANG_PREFILL_COMPACT_MM_IDS:-1}"
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_SM120_FLASHMLA_BACKEND=triton
export SGLANG_FLASHINFER_MOE_FUSED_FINALIZE=0

# Existing native SGLang feature switches, not release/profile selectors.
export SGLANG_DSV41_SM120_ATTN_ROUTING=1
export SGLANG_DSV41_SM120_ATTN_FUSED_EPILOGUE=1
export SGLANG_DSV41_SM120_SORTED_TOPK_INDICES=1
export SGLANG_DSV41_SM120_LEGACY_MHC_COMBINE=1
export SGLANG_DSV41_SM120_DENSE_FP8_TILES=1
export SGLANG_DSV41_SM120_CAKE_MEGAMOE=1

export NCCL_GIN_ENABLE=1
export NCCL_CUMEM_ENABLE=1
export NCCL_SHM_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export NCCL_NET_DISABLE_INTRA=1
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET
export FLASHINFER_CUDA_ARCH_LIST=12.0a
export FLASHINFER_WORKSPACE_BASE="${run_dir}/flashinfer_workspace"
export SGLANG_OPT_USE_MULTI_STREAM_OVERLAP=0
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
# Preserve installed toolchains and the extension cache before isolating HOME.
# Use the container's installed stable toolchain unless explicitly overridden.
export CARGO_HOME="${CARGO_HOME:-${HOME}/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-${HOME}/.rustup}"
export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}"
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-${HOME}/.cache/sglang}"
export HOME="${run_dir}/home"
export XDG_CACHE_HOME="${run_dir}/home/.cache"
export CUDA_CACHE_PATH="${XDG_CACHE_HOME}/cuda"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export CUTE_DSL_CACHE_DIR="${XDG_CACHE_HOME}/cute_dsl"
export TMPDIR="/tmp/dsv41-prefill-$$"
mkdir -p -- "$TMPDIR"

cd -- "$run_dir"
printf 'Source checkout: %s\nServer log: %s\n' "$repo_root" "$LOG_FILE"
python3 -u -m sglang.launch_server \
  --model-path "${MODEL_PATH:-/data/models/DeepSeek-V4.1-Flash-1017}" \
  --served-model-name DeepSeek-V4.1-Flash \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "${PORT:-30000}" \
  --tp-size 8 \
  --pp-size 1 \
  --attn-cp-size 8 \
  --ep-size 8 \
  --enable-decoder-swa-bounded-replay \
  --enable-prefill-cp \
  --cp-strategy interleave \
  --moe-runner-backend flashinfer_mxfp4 \
  --moe-a2a-backend none \
  --cpu-offload-gb 0 \
  --offload-group-size 0 \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode disabled \
  --disable-overlap-schedule \
  --skip-server-warmup \
  --context-length 106496 \
  --max-total-tokens 131072 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --max-running-requests 16 \
  --mem-fraction-static .91 \
  --enable-cache-report \
  --watchdog-timeout 1200 \
  --swa-prefix-tails 64 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 5 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-8998}" \
  --disaggregation-ib-device mlx5_bond_0,mlx5_bond_1,mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5,mlx5_bond_6,mlx5_bond_7 \
  "$@" 2>&1 | tee -a "$LOG_FILE"
