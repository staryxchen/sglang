# FlexKV integration

SGLang delegates host, SSD, and remote KV transfers to the external
[FlexKV package](https://github.com/taco-project/FlexKV). Ordinary models use
`FlexKVRadixCache(RadixCache)`. DeepSeek V4's split C4/C128/SWA layout uses
`FlexKVHybridRadixCache`, which wraps `UnifiedRadixCache(FULL, SWA)` and leaves
radix insertion, SWA state, and eviction accounting with the inner cache.

## Setup

Install compatible SGLang and FlexKV source revisions, including their required
kernel and native extensions. The FlexKV package must provide
`flexkv.integration.sglang.connector.FlexKVConnector` and
`FlexKVHostReleaseShim`. There is no connector or communication-layer copy in
this directory. Use the package's build instructions and the kernel version
required by your SGLang checkout.
Hybrid stores require the connector's `submit_store_kv_batch` and
`poll_store_kv_batch` APIs. Deploy the matching compiled FlexKV wheel together
with this adapter on every participating rank; their control wire formats must
match. Replacing Python sources beside an older `.so` does not update the running
connector.

Start with the [example configuration](example_config_mp.yaml), adjusting the
CPU pool to the host's available memory:

```bash
python3 -m sglang.launch_server \
  --model-path /path/to/model \
  --enable-flexkv \
  --flexkv-config-file /path/to/flexkv_config.yaml
```

`--radix-cache-backend=flexkv` also selects this backend, including prefetch and
periodic completion polling. Both forms honor `--flexkv-config-file` when
`FLEXKV_CONFIG_PATH` is unset. An existing `FLEXKV_CONFIG_PATH` takes precedence.

## Restore ownership

Both transfer modes perform a lookup in `match_prefix` and defer GPU allocation
and retrieval until scheduler admission has passed:

- **MP, synchronous default:** `retrieve_kv` waits for completion. The ordinary
  radix adapter publishes restored slots to the tree. A short result remains
  cached but is reported as an admission miss so recomputation is budgeted.
- **IP, `FLEXKV_ENABLE_LAYERWISE_TRANSFER=1`:** the adapter registers ownership
  before starting H2D. Per-layer transfer counters fence consumption during
  forward. Fresh slots remain request-owned until normal cache completion.
- **Hybrid:** both MP and IP restore into request-owned slots. Normal completion
  inserts them through the inner unified cache, preserving SWA semantics.

`flexkv_cache_lifecycle.py` contains the shared request identity, restore ledger,
lease validation, and prefetch methods. Every tracking key includes
`(rid, attempt_id)`, so stale cancellation cannot cancel a retry. Waiting-queue
and priority rematches preserve uncommitted restore slots. Reset fences the
connector before reclaiming allocations from the ledger, even when request
metadata is stale; failed frees retain their ledger entries.

An unexpected positive partial layerwise result is a connector contract
violation. Its count does not prove any destination is idle, so the adapter
retains ownership and raises instead of freeing a potentially active DMA tail.
This is not automatic request-level recovery.

After a complete hybrid SWA restore, an earlier GPU lookup's
`swa_branching_seqlen` repair boundary is obsolete when it is at or before
`req.prefix_len + restored_tokens`. Clear that covered boundary only after the
connector accepts the complete restore; retain a later boundary and preserve
the original boundary on lookup, allocation, or transfer failure. Otherwise
checkpoint can truncate insertion before the restored SWA tail: FULL overlap
then exists without a component-valid prefix, violating checkpoint's ownership
invariant. This does not relax SWA matching or replace layerwise DMA fences.

## Store ownership

A store retains its source radix receipt through GPU preparation, pinned-CPU
mapping staging, asynchronous reservation and launch, and DMA completion.
Request abort does not release those sources. Failed or uncertain submission
retains the receipt until reset successfully drains the connector.

The ordinary adapter uses `supports_async_store_slot_mapping` for deferred
mapping copies. Hybrid stores snapshot FULL and translated SWA mappings while
the source is locked, then immediately enqueue both CPU copies on the store
stream after its producer dependency. Scheduler polling only checks the common
ready prefix across ranks and submits one ordered batch; it does not restage
copies or admit unfinished D2H mappings.
At most one batch awaits reservation and launch acceptance; later scheduler ticks
poll without waiting. The owner filters retained CPU mappings and submits the
native tasks while model execution continues. The same unmatched-token mask
filters FULL and SWA, including SWA-tail-only checkpoints. Launch acknowledgement
does not release sources: ordinary transfer completion still owns that boundary.

All validation, readiness and completion collectives run on the scheduler
thread from rank-symmetric hooks; no background worker runs collectives, and
local-pressure `evict` never polls them. Pending sources also prevent physical
allocator compaction. Reset fences local mapping work, drains the complete
reservation/launch pipeline and transfer work, and only then releases receipts.
`release_host_resources` uses the same drain ordering before shutting down the
connector.

Hybrid stores capture page-aligned SWA/compress-state boundaries. The optional
`SGLANG_FLEXKV_SWA_GRID_PAGES` setting adds snapshots at chunk boundaries that
cross a grid multiple; zero retains the default boundary behavior.

## Optional prefetch and duplicate-restore deferral

[FlexKV #291](https://github.com/taco-project/FlexKV/pull/291) provides optional
chunked prefetch. It is disabled by default. Set `enable_chunked_prefetch=true`
and configure `prefetch_options` in FlexKV to select `wait_complete`, `timeout`,
or `best_effort`. `chunk_max_blocks` controls chunk size. See FlexKV's
`docs/design/chunked_prefetch_reference.md` for limits and policy details.

Queue entry submits the complete token hash chain and its candidate offset
without a foreground FlexKV lookup or GPU restore. Packed token arrays avoid
repeated list/NumPy conversions. Server/client control uses a persistent,
single-owner IPC worker with batched requests; native chunked control submits
to the existing task-runtime owner. Pending admission is not a cache miss.
Native non-chunked control retains its synchronous owner path.

The terminal progress completion callback prepares a held GET asynchronously
against an immutable query snapshot while model execution continues; it does not
wait for the next scheduler poll. Abort/reset owns its promise before progress
submission and drains any late GET before releasing the prefetch lease.
Prefetch readiness does not wait for this speculative match: delaying
eligibility can leave prefill batches underfilled.
Foreground lookup consumes it only when the complete tokens, mask and namespace
still match, waiting for its result if necessary. Changed queries cancel the
reservation and use ordinary lookup. The source lease stays live until lookup
takes over, or asynchronous cancellation finishes; pending is never a miss.

Scheduler candidacy signals demand; the connector stops new work according to
policy and drains claimed work before foreground lookup. Abort retains pending
admission until its eventual handle can be released; reset waits for this
retirement before reclaiming buffers. A timeout bounds new submissions, not
the total time including drain. Legacy prefetch remains available. Storage and
host attribution are distinct from proof of physical SSD or remote I/O.

`FLEXKV_DEFER_DUPLICATE_RESTORES=1` optionally defers identical host-prefix
restores on the ordinary IP path until the producer publishes its radix entry.
Waiters never borrow unfinished GPU slots. MP and hybrid caches do not use this
optimization. `FLEXKV_DEDUP_INDEXER_GROUP` is a separate FlexKV connector/layout
option; when changing layouts, use an empty or separately namespaced cache pool.

## Supported boundaries

- Speculative modes using EAGLE-style bigram radix keys (currently EAGLE,
  EAGLE3, and FROZEN_KV_MTP) are rejected before connector initialization.
  Their N KV slots depend on N+1 raw tokens; the connector's token-only key
  cannot preserve the extra boundary token. This applies to both ordinary
  and hybrid adapters and both backend-selection flags.
- Host/L3 reuse for `extra_key` (including LoRA) and `cache_salt` requires a
  connector advertising `supports_cache_namespace=True`. Lookup, Store and
  both prefetch modes pass the same single namespace component: compact JSON
  `["sglang-cache-v1", extra_key, cache_salt]`. Deferred Store copies retain it.
  Null and empty strings remain distinct; unscoped requests keep their existing
  keys. Older connectors safely skip all FlexKV I/O for scoped requests.
  Chunked prefetch also requires the namespace-aware #291 connector update.
  Deployments that previously published unscoped KV for namespaced requests
  must use a fresh host/remote cache pool to discard those old entries.
- DeepSeek V4 unified-KV, independent `--enable-hisparse` device-page mapping,
  and Mamba/SSM pools are unsupported.
- `--enable-streaming-session` is rejected: its wrapper can retain KV without
  calling the inner completion hooks needed to commit restore leases.
- `--enable-hierarchical-cache` cannot be combined with FlexKV; they implement
  different host-cache lifecycles.
- Cross-rank protocol support alone does not establish model correctness or
  performance for every TP/CP/PP/DP topology.

## Validation

Focused tests under `test/registered/unit/mem_cache/test_flexkv*` and
`test/registered/unit/managers/test_flexkv*` cover request identity, ownership,
abort/reset, admission, prefetch, namespace isolation, and Store locking. Run
these together with `test_registry.py`, `test_prefill_adder.py`, and
`test_evict_from_tree_cache.py` in a SGLang-compatible environment. They use
CPU tensors and mocked transfers and do not validate DMA or model outputs.
The hybrid wrapper regression also uses real requests, paged FULL/SWA
allocators, and both Python and Rust unified trees to exercise restored-prefix
checkpointing, FULL deduplication, SWA slot accounting, multi-tick admission,
abort/reset ordering, and compaction exclusion.

For device validation, record both source revisions and topology, compare full
output token sequences with a cold reference, and confirm actual Store/restore
transfers. A hit count or startup success alone is insufficient. In particular,
`flush_cache` calls the connector's reset; do not assume it preserves the CPU
cache. Cross-restart remote-cache tests need a separate persistent storage pool.
Historical benchmark numbers and earlier smoke results are not acceptance of a
new adapter or connector revision.
