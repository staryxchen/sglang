# Runtime examples

The below examples will mostly need you to start a server in a separate terminal before you can execute them. Please see in the code for detailed instruction.

## Native API

* `lora.py`: An example how to use LoRA adapters.
* `multimodal_embedding.py`: An example how perform [multi modal embedding](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct).
* `openai_batch_chat.py`: An example how to process batch requests for chat completions.
* `openai_batch_complete.py`: An example how to process batch requests for text completions.
* **`openai_chat_with_response_prefill.py`**:
  An example that demonstrates how to [prefill a response](https://eugeneyan.com/writing/prompting/#prefill-claudes-responses) using the OpenAI API by enabling the `continue_final_message` parameter.
  When enabled, the final (partial) assistant message is removed and its content is used as a prefill so that the model continues that message rather  than starting a new turn. See [Anthropic's prefill example](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/prefill-claudes-response#example-structured-data-extraction-with-prefilling) for more context.
* `reward_model.py`: An example how to extract scores from a reward model.
* `vertex_predict.py`: An example how to deploy a model to [Vertex AI](https://cloud.google.com/vertex-ai?hl=en).
* `chain_of_verification.py`: An example of [Chain-of-Verification (CoVe)](https://arxiv.org/abs/2309.11495) to reduce hallucinations. The model drafts an answer, then verifies it in a **fresh, isolated session** (no shared KV-cache) to avoid self-confirmation bias, and refines if needed.
## Engine

The `engine` folder contains that examples that show how to use [Offline Engine API](https://docs.sglang.io/basic_usage/offline_engine_api.html#Offline-Engine-API) for common workflows.

* `custom_server.py`: An example how to deploy a custom server.
* `embedding.py`: An example how to extract embeddings.
* `launch_engine.py`: An example how to launch the Engine.
* `offline_batch_inference_eagle.py`: An example how to perform speculative decoding using [EAGLE](https://docs.sglang.io/advanced_features/speculative_decoding.html).
* `offline_batch_inference_torchrun.py`: An example how to perform inference using [torchrun](https://pytorch.org/docs/stable/elastic/run.html).
* `offline_batch_inference_vlm.py`: An example how to use VLMs with the engine.
* `offline_batch_inference.py`: An example how to use the engine to perform inference on a batch of examples.

## Hidden States

The `hidden_states` folder contains examples on how to extract hidden states using SGLang. Please note that this might degrade throughput due to cuda graph rebuilding.

* `hidden_states_engine.py`: An example how to extract hidden states using the Engine API.
* `hidden_states_server.py`: An example how to extract hidden states using the Server API.

## Multimodal

SGLang supports multimodal inputs for various model architectures. The `multimodal` folder contains examples showing how to use urls, files or encoded data to make requests to multimodal models. Examples include querying the [Llava-OneVision](multimodal/llava_onevision_server.py) model (image, multi-image, video), Llava-backed [Qwen-Llava](multimodal/qwen_llava_server.py) and [Llama3-Llava](multimodal/llama3_llava_server.py) models (image, multi-image), and Mistral AI's [Pixtral](multimodal/pixtral_server.py) (image, multi-image).


## Token In, Token Out

The folder `token_in_token_out` shows how to perform inference, where we provide tokens and get tokens as response.

* `token_in_token_out_{llm|vlm}_{engine|server}.py`: Shows how to perform token in, token out workflow for llm/vlm using either the engine or native API.

## DeepSeek V4.1 Flash CP8 prefill

`start_dsv41_cp8_prefill.sh` runs the NVIDIA-delivered prefill computations
through native SGLang implementations, without `--forward-hooks`, dynamic
method replacement, or the delivery runtime on `PYTHONPATH`.

Requirements: Linux, eight SM120 GPUs, the frozen NVIDIA V016 container
dependencies (including FlashInfer/Cake and `/opt/dsv41-triton371`), a complete
vision-enabled checkpoint, and the container's existing IB/IPC/memlock setup.
The script launches PP1/TP8/CP8/EP8 interleave prefill with DSPARK block size 5
and Mooncake; matching decode and router processes remain separate.

Before isolating `HOME`, the launcher preserves `CARGO_HOME`, `RUSTUP_HOME`,
and `SGLANG_CACHE_DIR`. It selects the container's installed `stable` Rust
toolchain unless `RUSTUP_TOOLCHAIN` is explicitly supplied. This avoids losing
the installed compiler and extension cache, or implicitly downloading the
workspace-pinned toolchain during worker startup.

The delivery container uses `SGLANG_RUST_BUILD_MODE=never`. Before the first
launch from a source checkout, explicitly build the image and radix-tree
extensions into the persistent cache. From the repository root inside the container:

```bash
CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}" \
RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}" \
RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}" \
SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-$HOME/.cache/sglang}" \
CARGO_BUILD_JOBS=4 \
SGLANG_RUST_BUILD_MODE=auto \
PYTHONPATH="/opt/dsv41-triton371:$PWD/python" \
python3 -c "from sglang.srt.rust_extensions import load_rust_extension; load_rust_extension('sglang.srt.rust_extensions._multimodal'); from sglang.srt.mem_cache.rust_tree_core.extension import bindings"
```

This builds the requested production extensions only. The build-mode override
applies to this command, not the later service launch; the service retains its
cache-only policy and image preprocessing backend selection.
TreeCore must use its production loader, which supplies the active Torch
version, CUDA build, C++ ABI, and compatibility-header fingerprint.
Rebuild when the Rust source, compiler, Python ABI, or Torch installation changes.

The `feat/dsv41-nvidia-prefill-1102` branch starts from
`rc/dsv4.1f-pro5000-20261030` and includes the language-only multimodal PD
decode fix from `fix/dsv41-mm-pd-language-only-decode`
(`eb108a58d6a7dd051ace2a113b499df483b41b7c`, imported as `267c389bc4`).
Prefill and decode can use this same checkout. Keep `--language-model-only`
on DeepEP decode: it preprocesses images and accepts their transferred KV,
but does not load or execute ViT.

Embedding/output row optimizations require aligned TP8/CP8 interleave groups
with PP1/DP1. Their admission predicate describes model and topology constraints,
not a delivery version.
Source-provenance references retain NVIDIA's original filenames; implementation
descriptions and runtime diagnostics use model or algorithm names instead of
delivery revision labels.

From this checkout, inside the delivery container:

```bash
MODEL_PATH=/data/models/DeepSeek-V4.1-Flash-1017 \
  bash examples/runtime/start_dsv41_cp8_prefill.sh
```

The script uses port 30000 and bootstrap port 8998 by default. `PORT`,
`BOOTSTRAP_PORT`, `RUN_DIR`, `LOG_FILE`, and `MODEL_PATH` can be overridden;
additional arguments pass directly to `sglang.launch_server`. Symlinks to the
script resolve the source checkout correctly. `SGLANG_REPO_ROOT` can select
another checkout explicitly. This script never stops an existing service.

The existing native attention, mHC, index-order, dense-tile, and Cake feature
switches select their implementations. There is no release/profile selector.
L20 full-source-write bounded replay, Engram/vocabulary reduce-scatter, and
compact CP output use the delivered execution and input conditions. Image and
DSPARK hidden-state consumers retain their required full output paths.

Production forwards use a fixed policy: `mode="candidate"`,
`epoch="multimodal_validation"`, and `capture_isl=None`. The native forward path
and launchers no longer read or create `logits_control.json`; any leftover file
is ignored. An eligible, unknown exact padded projection shape now qualifies
once on its first eager prefill: full-tensor byte equality across all ranks,
then ABBA timing using the slowest rank. Both candidate trials must beat the
faster baseline by more than 5%. Acceptance and rejection are cached per shape.
This adds first-use latency (numerical checks and twelve timed projections);
warm representative shapes before measuring steady-state performance. CUDA
graph capture never qualifies unknown shapes, but can reuse accepted choices.
Additional hot MLA families still do not dynamically qualify on live requests.
Existing shape/topology guards remain unchanged.

The original multimodal format-patch retains the NVIDIA author's identity;
the native optimization ports are separate feature commits with source
provenance in their messages. The unified checkout passed real 1017-model
PD smoke on 2026-11-02: text, COCO, four images, and a 47,385-token
two-chunk image request, with DSPARK block size 5 on both roles.
The prefill trace showed three image owners executing ViT in the first chunk
and no repeated ViT work in the second, exercising future-image prefetch.
These are functional checks, not hook/native numerical parity, peak-memory,
TTFT, or throughput acceptance.

### ViT image DP and chunk lookahead

Jormtian's `c973a6e609ec464d14285a7ac881ea9a8d71a014` and
`0fd4ce6e14721d98363f4cffa3c21e632e886c3b` are ported in order with their
authors and source commit IDs retained. These are separate from the NVIDIA
delivery. The second commit reconciles per-rank cache misses and work plans
before embedding collectives and must not be omitted.

The port uses the existing opt-in CUDA PP1/TP8/CP8/EP8, attention TP1/DP1,
interleave prefill path. Complete images are assigned to CP-rank owners.
Each owner packs independent image attention sequences, then all ranks gather
the encoded spans and assemble full-order embeddings before token sharding.
ViT weights and embedding caches remain replicated; this is not ViT tensor
parallelism. Image DP and lookahead run on prefill, not language-only decode.

| Option | Default | Meaning |
|---|---:|---|
| `--disable-dsv41-vision-dp` | false | Restore the original image encoder; disable this DP, packing and prefetch path. |
| `--dsv41-vision-batch-max-patches` | 225792 | Input patch cap per rank per ViT forward; not a total memory limit. Must admit the largest image allowed by preprocessing. |
| `--dsv41-vision-target-patches-per-rank` | 7056 | Soft tail-batch fill target. Set to `0` to disable future-image prefetch while retaining DP and packing. |

Prefetch synchronously encodes future images from currently active requests
during the current prefill step. It does not run on a background stream or
overlap the language model. Additional ViT work and communication can increase
TTFT; better aggregate throughput does not imply unchanged latency. The defaults
are inherited scheduling limits, not measured PRO 5000 optima.

Both native launchers forward extra CLI arguments, so a no-prefetch comparison
uses `--dsv41-vision-target-patches-per-rank 0`; an original-encoder comparison
uses `--disable-dsv41-vision-dp`. No new launcher environment switch is needed.
For the current checkpoint, the cap must be at least 9189 input patches.
Packed SDPA masks, gathered spans, padding, workspaces and the LRU consume
additional memory beyond the patch cap; validate the actual attention backend
and peak memory before increasing batch sizes.
