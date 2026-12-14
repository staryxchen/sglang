# DeepSeek V4.1 SM120 unified MXFP8 dispatch

This branch starts at `d83ab7d27c5f1512a58ecaff30aa712772b31a4e` and migrates the fixed accepted table from `ad243a11276333018dfcbb47d62d62228e69bd3a`. It retains the original quantization, linear API, weights and communication. It does not contain the later WqB/WoB role adapters.

The existing `fp8_utils.flashinfer_mm_mxfp8` custom op is the single production entry. A versioned physical-contract table uses fixed b12x tactics for 166 physical contracts and explicit public b12x defaults for five others. Those five are `(N,K)=(32768,1280)`, `M=5,6,20,24,30`; preserving b12x is intentional. Backend/role/layer/rank are not lookup dimensions. Unknown shapes and unsupported ABI/backend return to the incoming original implementation. The current launch backend is `flashinfer_cutlass`, so an unknown production shape uses the new base's cutlass path. Selected-kernel failures propagate.

On SM120, both `baseline` and `sm120` workers perform the same early installed-library import and runtime checks after CUDA `set_device`, before distributed/model initialization and CUDA graphs. The installed b12x module patches CUTLASS scheduling on first import; this branch adds no scheduler monkeypatch and never reloads that module. Public b12x PDL=True is retained. The PID/device/implementation/profile/table identity and copied dispatch entries remain immutable for the worker lifetime.

## Worker environment

Use this source directory for **both** arms. Mount it at its absolute path inside the pinned image. Keep the original single-node DP8/EP8 launch arguments and `--fp8-gemm-backend flashinfer_cutlass`.

```sh
WORKSPACE=/cfs/ethanskwang/DS-V41-FLASH-WORKSPACE
SGLANG_SOURCE="$WORKSPACE/src/sglang-internal-w8a8-unified-20261029"
export PYTHONPATH="$SGLANG_SOURCE/python:$WORKSPACE/src/deepep-sm120-deepseek-v4.1-flash-20261022/python"
export SGLANG_DSV41_WOA_IMPL=sm120
export SGLANG_DSV41_FP4_INDEXER_IMPL=sm120

# A: new-base original cutlass; baseline is also the default when unset.
export SGLANG_DSV41_W8A8_GEMM_IMPL=baseline

# B: enable the committed fixed configuration instead of the preceding line.
export SGLANG_DSV41_W8A8_GEMM_IMPL=sm120
```

Pass these variables into the actual model workers when launching a container. The switch accepts only `baseline` or `sm120`; other values raise a startup error. With `sm120`, the worker automatically loads `python/sglang/srt/layers/quantization/configs/dsv41_sm120_w8a8_unified_v1.json` relative to the installed module. That fixed table and its runtime profile are committed in this branch and included by the package's `srt/**/*` package-data rule. No configuration path environment variable or external table is needed or supported. Restart workers to change the switch. No WqB/WoB implementation switch is needed. Both modes pin Torch `2.14.1+cu130`, FlashInfer `0.7.1`, SM120 with 110 SMs, and five installed library source hashes from `dsv41_sm120_runtime_v1.json`; incompatible configuration/runtime errors are explicit. The tested image digest is `sha256:9a7d12c6c5d8e8b04f48553bbc48712033912deb0836cc379ae89765c254ab45`.

## Validation and evidence

The initial kernel campaign at commit `e9fccb69` is under `/cfs/ethanskwang/AGENT_WORKSPACE/dsv41_w8a8_unified_migration_20261029`. The implementation-switch update leaves both committed JSON files and all kernel/dispatch helpers unchanged. Per the requested scope, this update changes code and documentation only; no acceptance or performance runs were started for it.

- `evidence/contract-mapping.json`: all 145 historical contracts and their new keys/actions.
- `evidence/source-frozen.json`, `helper-migration-proof.json`, `original-quantization-proof.json`: source identity and preserved implementations.
- `results/numeric-dynamic-01`: 290 true cases with independent FP32/FP64 references, 145 production-entry graphs and two same-address actual input updates each. All 290 outputs are byte-exact with historical reference R.
- `results/boundaries-01`: disabled mode/common import, fallback, selected-error propagation, immutable state and invalid config/runtime checks.
- `results/operator-comparison.csv`: historical/current R/B, current A/B, latency ratios and repeat drift separately.
- `results/full-chain-RB-01`, `full-chain-A-01`: genuine BF16 through the original quantizer and production wrapper, at the 22 family endpoints; consult their summaries for completion.
- `evidence/budget-frozen.json`: maximum 690 timing samples/6,900 timed calls, ten calls per graph and one replay per sample. No eager performance timing, search, automatic retries, expanded rank/layer/cache matrices, or model E2E timing.

R is only the offline historical mixed-backend reference. It is not a production role route. A=R shares measurements; ten A≠R points have separate disabled-worker measurements. The five preserved points use historical effective B=R, rather than rejected historical candidate timings. The report marks repeat drift above 3% or unverified gains as pending, without changing the fixed table. Operator results do not establish model E2E throughput gains.
