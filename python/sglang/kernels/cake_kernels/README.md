# Cake kernels

This directory owns thin adapters to Cake-generated implementations distributed
by FlashInfer. Generated CUDA sources and JIT caches remain owned by FlashInfer.
As with `kda_kernels/`, runtime consumers import the operator facade under
`sglang.kernels.ops`; importing the namespace must not initialize a backend.

Backend selection must preserve the operator's dtype, layout, state, mutation,
and numerical contract. In particular, Cake top-k-then-top-p sampling is not a
drop-in replacement for joint top-k/top-p filtering. Prepared plans must remain
valid when input contents and buffers change across calls and CUDA Graph replay.

The sampler's softmax fast path accepts FP32 contiguous logits on SM103,
small batches and large vocabularies. The sampler retains its existing filtering
and random-number generation, and deterministic inference retains torch.softmax.
Other operators require their own numerical and real-model performance evidence
before being added here.

The fast path also requires FlashInfer's `cake_blackwell_softmax` module. Older
FlashInfer installations retain Torch softmax; this adapter does not change
SGLang's dependency pins.

## DeepSeek-V4.1 prefill MegaMoE

The native model adapter in `sglang.srt.models.deepseek_v4_cake_megamoe`
converts packed routed/shared weights during `finalize_cuda_graph_capture`.
With `SGLANG_DSV41_SM120_CAKE_MEGAMOE=1`, each resident layer captures its own
weight-specific graphs for exactly 13, 16, 26, 28, 32, 40, 48, 52, 64, 80,
96, 112, 128, 160, 192, 256 and 4096 local rows. All layers share the
shape-specific input tensors and pooled workspace. Calls must remain serial
on one CUDA stream; outputs are workspace views consumed before the next FFN.
Unsupported row counts use eager Cake without padding to another graph shape.
Offloaded layers always use eager Cake, preserving weight-ring scheduling and
avoiding captured addresses of recycled ring slots.

When weight offload is enabled, local rank zero drops the checkpoint page cache
before the host copies are registered; all ranks wait at the world barrier
before proceeding. This avoids competing page-cache drops and frees normal
memory needed by the CUDA driver even when a reserved HugePage pool is available.

Engram's host-table backing is configured independently with
`SGLANG_DSV41_ENGRAM_HOST_TABLE_HUGETLB` and
`SGLANG_DSV41_ENGRAM_HOST_TABLE_NUMA`. Both the hugetlb path and its THP fallback
use the same registration step after mapping. Per-rank tables retain bounded
registration slabs aligned to the selected backing's page size; a registration
failure unregisters the already registered slabs before raising.

Initialization compares each graph's output bytes with eager execution using
the actual layer weights. This preserves the vendor's startup qualification;
live requests do not duplicate eager work for additional shadow checks,
matching the delivered candidate configuration with `capture_isl=None`.
A shared device-side OR latch
preserves protocol errors before another invocation clears the workspace flag;
asynchronous assertions fail closed without a host synchronization per FFN.
Native gates, six routed experts, vision routing, and the full FP8 shared expert
are unchanged. Original parameters are released once the canonical packed
weights own their storage, before constructing the Cake backend; conversion is
not reversible to the native FFN.

Graph behavior is ported from NVIDIA's
`megamoe_model_runtime_5500_graph_v007.py`, with weight/staging contracts from
`megamoe_weight_adapter_v98.py` and `mega_layer_staged_v95.py`. Runtime hooks,
expert-placement experiments, and control-file observers are not installed.

Cake conversion also enables fused K32 activation staging, ported directly from
NVIDIA's `fused_cake_stage_v006.py` into the native Cake staging/backend call.
Before warmup or graph capture, initialization compares FP8 code bytes and
UE8M0 scale bytes against the original Torch quantizer for every finite BF16
value in constant groups and two seeded random permutations. It selects the
matching reciprocal-multiply or round-to-nearest division form; a mismatch
aborts initialization. No imported function bindings are replaced.

The fused path writes directly into the fixed workspace buffers for contiguous
CUDA BF16 `[rows, 5120]` inputs with quantization enabled and contiguous output
buffers. Other dtypes, widths, layouts, and prequantized inputs retain native
staging. Routing IDs and weights are copied by the same native staging function.
Both eager Cake (including offloaded layers) and all subsequently captured
graphs use the qualified fused implementation.
