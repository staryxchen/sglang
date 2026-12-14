// Copyright (c) 2026 FlashInfer team.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <flashinfer/attention/sparse_mla_sm120/compute/packed_to_bf16.cuh>
#include <flashinfer/attention/sparse_mla_sm120/kernels/dsv41_bf16/resources.cuh>
#include <flashinfer/attention/sparse_mla_sm120/model/dsv41_layout.cuh>

namespace flashinfer::sparse_mla_sm120::kernels::dsv41_bf16 {

// Each lane owns sixteen consecutive D elements in one physical candidate row.
// Both 8-value vectors have an identical page, slot, and scale group. One warp
// covers D=512. Only the memory loader is specialized; the attention loop stays single.
template<bool Fp4, int Page>
__device__ __forceinline__ void load_paired_columns(Dsv41Bf16Smem& sm, const uint8_t* cache,
                                                     int pbs, size_t stride) {
  using R = Dsv41Bf16Resources;
  static_assert(R::Geometry::D_QK == 512 && R::VECTOR_ELEMS == 8);
  constexpr int group = Fp4 ? Dsv41Fp4Layout::SCALE_GROUP : Dsv41Fp8Layout::QUANT_TILE;
  static_assert(group % 16 == 0);
  const int lane = threadIdx.x & 31, d = lane * 16;
  const int page_size = Page ? Page : pbs;
  const bool pow2 = (page_size & (page_size - 1)) == 0;
  const int shift = __ffs(page_size) - 1;
  for (int row = threadIdx.x >> 5; row < R::CANDIDATES; row += R::BLOCK_THREADS / 32) {
    const int index = sm.valid[row];
    uint4 raw = {};
    uint32_t code = 0;
    if (index >= 0) {
      const int page = pow2 ? index >> shift : index / page_size;
      const int slot = index - page * page_size;
      const uint8_t* base = cache + size_t(page) * stride;
      const auto data_offset = Dsv41Fp4Layout::selected_data_offset<Dsv41Fp8Layout>(Fp4, slot);
      const auto scale_offset =
          Dsv41Fp4Layout::selected_scale_offset<Dsv41Fp8Layout>(Fp4, size_t(page_size), slot);
      const uint8_t* src = base + data_offset + (Fp4 ? d / 2 : d);
      const uint8_t* scale_ptr = base + scale_offset + d / group;
      if constexpr (Fp4)
        asm volatile("ld.global.v2.u32 {%0,%1}, [%2];" : "=r"(raw.x), "=r"(raw.y) : "l"(src));
      else
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w) : "l"(src));
      asm volatile("ld.global.u8 %0, [%1];" : "=r"(code) : "l"(scale_ptr));
    }
    const __nv_bfloat162 scale = decode_e4m3_or_ue8m0_scale_bf16(code, Fp4);
    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      __nv_bfloat162 pairs[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int offset = (4 * v + k) * (Fp4 ? 8 : 16);
        const uint32_t packed = words[offset / 32] >> (offset % 32);
        pairs[k] = __hmul2(decode_e2m1_or_e4m3_pair_bf16(packed, Fp4), scale);
      }
      *reinterpret_cast<uint4*>(&sm.kv[row][d + v * R::VECTOR_ELEMS]) =
          *reinterpret_cast<const uint4*>(pairs);
    }
  }
}

template<bool Fp4>
__device__ __forceinline__ void load_local_page(Dsv41Bf16Smem& sm, const uint8_t* kv,
                                                 int pbs, size_t stride) {
  if (pbs == 128)
    load_paired_columns<Fp4, 128>(sm, kv, pbs, stride);
  else if (pbs == 256)
    load_paired_columns<Fp4, 256>(sm, kv, pbs, stride);
  else
    load_paired_columns<Fp4, 0>(sm, kv, pbs, stride);
}

}  // namespace flashinfer::sparse_mla_sm120::kernels::dsv41_bf16
