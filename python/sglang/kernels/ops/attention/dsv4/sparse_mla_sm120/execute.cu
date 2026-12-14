#include <flashinfer/attention/sparse_mla_sm120/execution/merge.cuh>
#include "prefill.cuh"
#include "decode.cuh"
// Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// TVM-FFI binding for sparse-MLA SM120 paged attention.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <flashinfer/attention/sparse_mla_sm120/execution/attention_plan.h>
#include <flashinfer/attention/sparse_mla_sm120/model/model_type.h>
#include <tvm/ffi/container/array.h>

#include <flashinfer/attention/sparse_mla_sm120/model/dsv41_layout.cuh>

#include "attention_descriptor.h"
#include "attention_dispatch.h"
#include "attention_validation.h"

using tvm::ffi::Optional;

namespace flashinfer::sparse_mla_sm120 {

using bf16 = __nv_bfloat16;

void ExecuteAttentionPlan(ffi::Module descriptor, TensorView q, TensorView cache,
                          TensorView indices, TensorView mid, TensorView mlse, TensorView output,
                          TensorView lse, double scale, Optional<TensorView> lengths,
                          Optional<TensorView> sink, Optional<TensorView> extra_cache,
                          Optional<TensorView> extra_indices, Optional<TensorView> extra_lengths,
                          double lse_scale) {
  const auto& plan = execution::unpack_plan(descriptor, false);
  const auto& m = plan.metadata;
  const auto format = cache_format_info(static_cast<ModelType>(m.model));
  const bool inline_scale = format.inline_scale;
  const size_t q_alignment = plan.numeric == execution::NumericRoute::QkBF16PvFP8       ? 2
                             : plan.implementation == execution::Implementation::SwapAB ? 8
                                                                                        : 16;
  check_decode_tensors(q, cache, indices, mid, mlse, output, lse, plan.chunk_capacity, q_alignment);
  TVM_FFI_ICHECK(q.size(0) == m.tokens && q.size(1) == m.heads && indices.size(-1) == m.topk &&
                 indices.stride(0) == int64_t(m.indices_stride) &&
                 lse.stride(0) == int64_t(m.lse_stride))
      << "execution plan tensor metadata mismatch";
  const auto mt = static_cast<ModelType>(m.model);
  TVM_FFI_ICHECK_EQ(q.size(2), format.query_dim) << "execution plan query width mismatch";
  const auto layout = parse_paged_kv_layout(cache, bytes_per_token(mt), inline_scale, "kv_cache");
  TVM_FFI_ICHECK(layout.page_block_size == m.page_size &&
                 layout.stride_kv_block == m.page_stride_bytes &&
                 layout.stride_kv_row == size_t(m.row_stride_bytes))
      << "execution plan cache metadata mismatch";
  TVM_FFI_ICHECK(m.variant == 0 || !inline_scale ||
                 m.page_stride_bytes == size_t(m.page_size) * m.row_stride_bytes)
      << "execution plan inline prefill stride mismatch";
  TVM_FFI_ICHECK(lengths.has_value() == m.has_lengths && sink.has_value() == m.has_sink &&
                 extra_lengths.has_value() == m.has_extra_lengths &&
                 extra_cache.has_value() == (m.extra_topk > 0) &&
                 extra_indices.has_value() == extra_cache.has_value())
      << "execution plan optional metadata mismatch";
  check_attention_vector(q, lengths, m.tokens, dl_int32, "topk_length");
  check_attention_vector(q, sink, m.heads, dl_float32, "attn_sink");
  check_attention_vector(q, extra_lengths, m.tokens, dl_int32, "extra_topk_length");
  execution::AttentionParams p{};
  p.num_heads = m.heads;
  p.topk = m.topk;
  p.num_tokens = m.tokens;
  p.allocated_splits = plan.chunk_capacity;
  p.chunks_per_block = plan.cpb;
  p.sm_scale = scale;
  p.lse_scale = lse_scale;
  p.q = static_cast<const bf16*>(q.data_ptr());
  p.kv = static_cast<const uint8_t*>(cache.data_ptr());
  p.indices = static_cast<const int32_t*>(indices.data_ptr());
  p.mid_out = static_cast<bf16*>(mid.data_ptr());
  p.mid_lse = static_cast<float*>(mlse.data_ptr());
  p.output = static_cast<bf16*>(output.data_ptr());
  p.out_lse = static_cast<float*>(lse.data_ptr());
  p.page_stride_bytes = m.page_stride_bytes;
  p.page_size = m.page_size;
  p.indices_stride_elems = m.indices_stride;
  p.out_lse_stride_elems = m.lse_stride;
  p.extra_fp4 = m.extra_fp4;
  p.topk_length =
      lengths.has_value() ? static_cast<const int*>(lengths.value().data_ptr()) : nullptr;
  p.attn_sink = sink.has_value() ? static_cast<const float*>(sink.value().data_ptr()) : nullptr;
  if (extra_cache.has_value()) {
    const auto& ex = extra_cache.value();
    const auto& ix = extra_indices.value();
    check_attention_device(q, ex, "extra_kv_cache");
    check_attention_device(q, ix, "extra_indices");
    CHECK_INPUT_TYPE(ix, dl_int32);
    TVM_FFI_ICHECK(ix.ndim() == 2 && ix.size(0) == m.tokens && ix.size(1) == m.extra_topk &&
                   ix.stride(0) == int64_t(m.extra_indices_stride) && ix.stride(1) == 1)
        << "execution plan extra indices mismatch";
    const auto el = parse_paged_kv_layout(
        ex, m.extra_fp4 ? Dsv41Fp4Layout::BYTES_PER_TOKEN : bytes_per_token(mt), false,
        "extra_kv_cache");
    TVM_FFI_ICHECK(el.page_block_size == m.extra_page_size &&
                   el.stride_kv_block == m.extra_page_stride_bytes)
        << "execution plan extra cache mismatch";
    p.extra_kv = static_cast<const uint8_t*>(ex.data_ptr());
    p.extra_indices = static_cast<const int32_t*>(ix.data_ptr());
    p.extra_topk = m.extra_topk;
    p.extra_page_size = m.extra_page_size;
    p.extra_page_stride_bytes = m.extra_page_stride_bytes;
    p.extra_indices_stride_elems = m.extra_indices_stride;
    p.extra_topk_length = extra_lengths.has_value()
                              ? static_cast<const int*>(extra_lengths.value().data_ptr())
                              : nullptr;
  }
  if (m.variant == 0) check_decode_scratch_capacity(q, mid, mlse, plan.chunk_capacity);
  ffi::CUDADeviceGuard guard(q.device().device_id);

  constexpr int heads = 64;
  using R = kernels::dsv41_bf16::Dsv41Bf16Resources;
  TVM_FFI_ICHECK(m.model == int(ModelType::DSV4_1) && m.heads == heads && m.extra_fp4 &&
                 plan.implementation == execution::Implementation::FullBF16);
  cudaStream_t stream = get_stream(q.device());
  if (m.variant == 1) {
    auto kernel = kernels::dsv41_bf16::sparse_mla_prefill_dsv41_bf16_kernel_gather_specialized<heads, true>;
    const size_t bytes = sizeof(kernels::dsv41_bf16::Dsv41Bf16Smem);
    static thread_local int configured_device = -1;
    if (configured_device != q.device().device_id) {
      TVM_FFI_ICHECK_EQ(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            int(bytes)), cudaSuccess);
      configured_device = q.device().device_id;
    }
    dim3 grid(m.tokens * ((heads + R::HEADS_PER_CTA - 1) / R::HEADS_PER_CTA));
    cudaLaunchConfig_t config{grid, dim3(R::BLOCK_THREADS), bytes, stream, nullptr, 0};
    void* args[] = {(void*)&p};
    TVM_FFI_ICHECK_EQ(cudaLaunchKernelExC(&config, (const void*)kernel, args), cudaSuccess);
    return;
  }
  TVM_FFI_ICHECK(m.variant == 0 && plan.specialized_heads == heads);
  auto kernel = kernels::dsv41_bf16::sparse_mla_decode_dsv41_bf16_kernel_gather_specialized<heads, true>;
  TVM_FFI_ICHECK_EQ(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        int(plan.shared_bytes)), cudaSuccess);
  kernel<<<dim3(m.tokens, plan.head_blocks, p.allocated_splits), dim3(plan.block_threads),
           plan.shared_bytes, stream>>>(
      p.q, p.kv, p.indices, p.mid_out, p.mid_lse, p.topk_length, p.extra_kv, p.extra_indices,
      p.extra_topk_length, p.extra_topk, p.extra_page_size, p.extra_page_stride_bytes,
      m.tokens, heads, p.topk, p.allocated_splits, p.chunks_per_block, p.sm_scale,
      p.page_stride_bytes, p.indices_stride_elems, p.extra_indices_stride_elems, p.page_size);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess);
  constexpr int merge_threads = 64;
  sparse_mla_decode_dsv4_merge_kernel<heads, 512, merge_threads, 512 / merge_threads>
      <<<dim3(m.tokens, heads), dim3(merge_threads), size_t(p.allocated_splits) * sizeof(float),
         stream>>>(p.mid_out, p.mid_lse, p.output, p.out_lse, p.attn_sink, m.tokens,
                   p.allocated_splits, heads, plan.head_blocks * R::HEADS_PER_CTA,
                   p.out_lse_stride_elems, p.lse_scale);
  TVM_FFI_ICHECK_EQ(cudaGetLastError(), cudaSuccess);
}
}  // namespace flashinfer::sparse_mla_sm120
TVM_FFI_DLL_EXPORT_TYPED_FUNC(execute_attention, flashinfer::sparse_mla_sm120::ExecuteAttentionPlan)
;
