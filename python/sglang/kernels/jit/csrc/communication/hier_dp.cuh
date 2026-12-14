// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <cstring>
#include <limits>

namespace sglang::hier_dp {

inline constexpr int32_t kMaxRanks = 8;
inline constexpr int32_t kMaxBlocks = 64;
inline constexpr int64_t kFlagBytes = 4096;
static_assert(kFlagBytes >= kMaxRanks * kMaxBlocks * sizeof(uint32_t));
static_assert(sizeof(cudaIpcMemHandle_t) == 64);

namespace details {

struct Ptrs {
  char* p[kMaxRanks];
};

// Raw system-scope acquire/release and cache-global vector accesses implement
// the peer-visible handshake; ordinary cached loads/stores cannot replace them.
SGL_DEVICE void st_release_sys(uint32_t* ptr, uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(value) : "memory");
}

SGL_DEVICE uint32_t ld_acquire_sys(const uint32_t* ptr) {
  uint32_t value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
  return value;
}

SGL_DEVICE void signal_and_wait(const Ptrs& flags, int32_t group_size, int32_t me, int32_t block, uint32_t epoch) {
  __syncthreads();
  if (threadIdx.x < group_size && threadIdx.x != me) {
    __threadfence_system();
    st_release_sys(reinterpret_cast<uint32_t*>(flags.p[threadIdx.x]) + me * kMaxBlocks + block, epoch);
  }
  if (threadIdx.x < group_size && threadIdx.x != me) {
    const auto* flag = reinterpret_cast<const uint32_t*>(flags.p[me]) + threadIdx.x * kMaxBlocks + block;
    while (static_cast<int32_t>(ld_acquire_sys(flag) - epoch) < 0) {
    }
  }
  __syncthreads();
}

// Chunk g contains nsub sub-blocks. Mapping permutes these sub-blocks into
// flat rank order; a null mapping leaves the concatenated chunks unchanged.
SGL_DEVICE int64_t
map_index(const int32_t* __restrict__ mapping, int64_t nsub, int64_t sub, int32_t g, int64_t nvec, int64_t i) {
  if (mapping == nullptr) return static_cast<int64_t>(g) * nvec + i;
  const int64_t j = i / sub;
  return static_cast<int64_t>(mapping[g * nsub + j]) * sub + (i - j * sub);
}

__global__ void ag_kernel(
    Ptrs data,
    Ptrs flags,
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* ctr,
    int32_t group_size,
    int32_t me,
    int64_t nvec,
    int64_t nmax,
    const int32_t* __restrict__ mapping,
    int64_t nsub,
    int64_t sub) {
  const int32_t block = blockIdx.x;
  const int32_t num_blocks = gridDim.x;
  __shared__ uint32_t shared_epoch;
  if (threadIdx.x == 0) shared_epoch = ctr[block] + 1;
  __syncthreads();
  const uint32_t epoch = shared_epoch;
  const int64_t base = static_cast<int64_t>(epoch & 1) * group_size * nmax;
  const int64_t per_block = (nvec + num_blocks - 1) / num_blocks;
  const int64_t lo = min(nvec, static_cast<int64_t>(block) * per_block);
  const int64_t hi = min(nvec, lo + per_block);
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    const uint4 value = inp[i];
    out[map_index(mapping, nsub, sub, me, nvec, i)] = value;
#pragma unroll
    for (int p = 0; p < kMaxRanks; ++p) {
      if (p < group_size && p != me)
        __stcg(reinterpret_cast<uint4*>(data.p[p]) + base + static_cast<int64_t>(me) * nvec + i, value);
    }
  }
  signal_and_wait(flags, group_size, me, block, epoch);
  const auto* recv = reinterpret_cast<const uint4*>(data.p[me]) + base;
  for (int32_t g = 0; g < group_size; ++g) {
    if (g == me) continue;
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x)
      out[map_index(mapping, nsub, sub, g, nvec, i)] = __ldcg(recv + static_cast<int64_t>(g) * nvec + i);
  }
  if (threadIdx.x == 0) ctr[block] = epoch;
}

SGL_DEVICE void accumulate_bf16(float* accum, const uint4& value) {
  const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&value);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 pair = __bfloat1622float2(pairs[k]);
    accum[2 * k] += pair.x;
    accum[2 * k + 1] += pair.y;
  }
}

__global__ void rs_kernel(
    Ptrs data,
    Ptrs flags,
    const uint4* __restrict__ inp,
    uint4* __restrict__ out,
    uint32_t* ctr,
    int32_t group_size,
    int32_t me,
    int64_t nvec,
    int64_t nmax,
    const int32_t* __restrict__ mapping,
    int64_t nsub,
    int64_t sub) {
  const int32_t block = blockIdx.x;
  const int32_t num_blocks = gridDim.x;
  __shared__ uint32_t shared_epoch;
  if (threadIdx.x == 0) shared_epoch = ctr[block] + 1;
  __syncthreads();
  const uint32_t epoch = shared_epoch;
  const int64_t base = static_cast<int64_t>(epoch & 1) * group_size * nmax;
  const int64_t per_block = (nvec + num_blocks - 1) / num_blocks;
  const int64_t lo = min(nvec, static_cast<int64_t>(block) * per_block);
  const int64_t hi = min(nvec, lo + per_block);
#pragma unroll
  for (int p = 0; p < kMaxRanks; ++p) {
    if (p < group_size && p != me) {
      auto* dst = reinterpret_cast<uint4*>(data.p[p]) + base + static_cast<int64_t>(me) * nvec;
      for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x)
        __stcg(dst + i, inp[map_index(mapping, nsub, sub, p, nvec, i)]);
    }
  }
  signal_and_wait(flags, group_size, me, block, epoch);
  const auto* recv = reinterpret_cast<const uint4*>(data.p[me]) + base;
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
    float accum[8] = {};
    accumulate_bf16(accum, inp[map_index(mapping, nsub, sub, me, nvec, i)]);
    for (int32_t p = 0; p < group_size; ++p) {
      if (p != me) accumulate_bf16(accum, __ldcg(recv + static_cast<int64_t>(p) * nvec + i));
    }
    uint4 value;
    auto* pairs = reinterpret_cast<__nv_bfloat162*>(&value);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      pairs[k] = __floats2bfloat162_rn(accum[2 * k], accum[2 * k + 1]);
    out[i] = value;
  }
  if (threadIdx.x == 0) ctr[block] = epoch;
}

inline void check_pointer(int64_t ptr, int64_t alignment) {
  CHECK_HOST(ptr > 0 && ptr % alignment == 0) << "Invalid or misaligned IPC collective pointer";
}

inline Ptrs to_ptrs(const tvm::ffi::Array<int64_t>& pointers, int64_t alignment) {
  CHECK_HOST(pointers.size() >= 2 && pointers.size() <= kMaxRanks) << "IPC group size must be in [2, 8]";
  Ptrs result{};
  for (size_t i = 0; i < pointers.size(); ++i) {
    check_pointer(pointers[i], alignment);
    result.p[i] = reinterpret_cast<char*>(pointers[i]);
  }
  return result;
}

}  // namespace details

/// \brief Allocate independently exportable, zero-initialized CUDA IPC storage.
inline int64_t alloc_buf(int64_t nbytes) {
  CHECK_HOST(nbytes > 0) << "IPC allocation size must be positive";
  void* ptr = nullptr;
  // The environment allocator can use VMM/suballocations that cannot be
  // independently exported with cudaIpcGetMemHandle; raw cudaMalloc is required.
  CHECK_CUDA(cudaMalloc(&ptr, static_cast<size_t>(nbytes)));
  try {
    CHECK_CUDA(cudaMemset(ptr, 0, static_cast<size_t>(nbytes)));
    CHECK_CUDA(cudaDeviceSynchronize());
  } catch (...) {
    cudaFree(ptr);
    throw;
  }
  return reinterpret_cast<int64_t>(ptr);
}

/// \brief Release locally allocated storage after all peer mappings are closed.
inline void free_buf(int64_t ptr) {
  details::check_pointer(ptr, 16);
  CHECK_CUDA(cudaFree(reinterpret_cast<void*>(ptr)));
}

/// \brief Write the CUDA IPC handle into a caller-owned CPU uint8[64] tensor.
inline void get_handle(int64_t ptr, tvm::ffi::TensorView handle) {
  details::check_pointer(ptr, 16);
  host::TensorMatcher({64}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(handle);
  cudaIpcMemHandle_t ipc_handle;
  CHECK_CUDA(cudaIpcGetMemHandle(&ipc_handle, reinterpret_cast<void*>(ptr)));
  std::memcpy(handle.data_ptr(), &ipc_handle, sizeof(ipc_handle));
}

/// \brief Map a peer allocation from its CPU uint8[64] CUDA IPC handle.
inline int64_t open_handle(tvm::ffi::TensorView handle) {
  host::TensorMatcher({64}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(handle);
  cudaIpcMemHandle_t ipc_handle;
  std::memcpy(&ipc_handle, handle.data_ptr(), sizeof(ipc_handle));
  void* ptr = nullptr;
  CHECK_CUDA(cudaIpcOpenMemHandle(&ptr, ipc_handle, cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ptr);
}

/// \brief Close a peer mapping after its last kernel use has completed.
inline void close_handle(int64_t ptr) {
  details::check_pointer(ptr, 16);
  CHECK_CUDA(cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr)));
}

/// \brief Launch the raw-pointer transport on the supplied CUDA stream.
/// \note Callers own allocation capacities and mapping-value validation.
inline void launch(
    bool is_ag,
    tvm::ffi::Array<int64_t> data,
    tvm::ffi::Array<int64_t> flags,
    int64_t inp,
    int64_t out,
    int64_t ctr,
    int64_t me,
    int64_t nvec,
    int64_t nmax,
    int64_t nblocks,
    int64_t nthreads,
    int64_t map_ptr,
    int64_t nsub,
    int64_t sub,
    int64_t stream) {
  const auto data_ptrs = details::to_ptrs(data, 16);
  const auto flag_ptrs = details::to_ptrs(flags, alignof(uint32_t));
  const int64_t group_size = static_cast<int64_t>(data.size());
  CHECK_HOST(data.size() == flags.size()) << "Data and flag peer counts differ";
  CHECK_HOST(me >= 0 && me < group_size) << "Local IPC rank is out of range";
  CHECK_HOST(nblocks >= 1 && nblocks <= kMaxBlocks) << "IPC blocks must be in [1, 64]";
  CHECK_HOST(nthreads >= group_size && nthreads <= 1024) << "IPC threads must be in [group_size, 1024]";
  CHECK_HOST(nvec >= 0 && nmax > 0 && nvec <= nmax) << "IPC vector count exceeds capacity";
  CHECK_HOST(nmax <= std::numeric_limits<int64_t>::max() / (2 * group_size * sizeof(uint4)))
      << "IPC capacity arithmetic overflow";
  CHECK_HOST(map_ptr == 0 || (nsub > 0 && sub > 0 && nvec / sub == nsub && nvec % sub == 0))
      << "Invalid IPC permutation dimensions";
  if (map_ptr != 0) {
    details::check_pointer(map_ptr, alignof(int32_t));
    CHECK_HOST(nsub <= std::numeric_limits<int32_t>::max() / group_size) << "IPC permutation is too large";
  }
  if (nvec != 0) {
    details::check_pointer(inp, 16);
    details::check_pointer(out, 16);
  }
  details::check_pointer(ctr, alignof(uint32_t));
  const auto* mapping = reinterpret_cast<const int32_t*>(map_ptr);
  auto launcher = host::LaunchKernel(
      dim3(static_cast<uint32_t>(nblocks)),
      dim3(static_cast<uint32_t>(nthreads)),
      reinterpret_cast<cudaStream_t>(stream));
  if (is_ag) {
    launcher(
        details::ag_kernel,
        data_ptrs,
        flag_ptrs,
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(out),
        reinterpret_cast<uint32_t*>(ctr),
        static_cast<int32_t>(group_size),
        static_cast<int32_t>(me),
        nvec,
        nmax,
        mapping,
        nsub,
        sub);
  } else {
    launcher(
        details::rs_kernel,
        data_ptrs,
        flag_ptrs,
        reinterpret_cast<const uint4*>(inp),
        reinterpret_cast<uint4*>(out),
        reinterpret_cast<uint32_t*>(ctr),
        static_cast<int32_t>(group_size),
        static_cast<int32_t>(me),
        nvec,
        nmax,
        mapping,
        nsub,
        sub);
  }
}

/// \brief Validate tensor capacities and launch a bytewise AG or BF16 RS.
inline void exchange(
    bool is_ag,
    tvm::ffi::Array<int64_t> data,
    tvm::ffi::Array<int64_t> flags,
    tvm::ffi::TensorView inp,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView ctr,
    int64_t me,
    int64_t nvec,
    int64_t nmax,
    int64_t nblocks,
    int64_t nthreads,
    tvm::ffi::Optional<tvm::ffi::TensorView> mapping,
    int64_t nsub,
    int64_t sub,
    int64_t stream) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  device.verify(inp.device());
  device.verify(out.device());
  CHECK_HOST(inp.is_contiguous() && out.is_contiguous()) << "IPC tensors must be contiguous";
  auto dtype = SymbolicDType{};
  dtype.verify(inp.dtype());
  dtype.verify(out.dtype());
  CHECK_HOST(inp.dtype().bits >= 8 && inp.dtype().bits % 8 == 0 && inp.dtype().lanes == 1)
      << "IPC tensors require a byte-addressable scalar dtype";
  if (!is_ag) CHECK_HOST(is_type<bf16_t>(inp.dtype())) << "IPC reduce-scatter requires BF16";
  const int64_t group_size = static_cast<int64_t>(data.size());
  CHECK_HOST(group_size >= 2 && group_size <= kMaxRanks) << "IPC group size must be in [2, 8]";
  CHECK_HOST(nvec >= 0 && nvec <= std::numeric_limits<int64_t>::max() / (group_size * sizeof(uint4)))
      << "IPC tensor size arithmetic overflow";
  const int64_t inp_vectors = is_ag ? nvec : group_size * nvec;
  const int64_t out_vectors = is_ag ? group_size * nvec : nvec;
  const int64_t element_bytes = static_cast<int64_t>(dtype_bytes(inp.dtype()));
  CHECK_HOST(
      inp.numel() >= inp_vectors * sizeof(uint4) / element_bytes && inp_vectors * sizeof(uint4) % element_bytes == 0)
      << "IPC input tensor is too small";
  CHECK_HOST(
      out.numel() >= out_vectors * sizeof(uint4) / element_bytes && out_vectors * sizeof(uint4) % element_bytes == 0)
      << "IPC output tensor is too small";
  auto num_counters = SymbolicSize{"num_counters"};
  TensorMatcher({num_counters}).with_dtype<int32_t>().with_device(device).ensure_alignment(4).verify(ctr);
  CHECK_HOST(nblocks >= 1 && ctr.numel() >= nblocks) << "IPC epoch counter tensor is too small";
  int64_t map_ptr = 0;
  if (mapping.has_value()) {
    CHECK_HOST(nsub > 0 && nsub <= std::numeric_limits<int32_t>::max() / group_size)
        << "IPC permutation size is out of range";
    TensorMatcher({group_size * nsub})
        .with_dtype<int32_t>()
        .with_device(device)
        .ensure_alignment(4)
        .verify(mapping.value());
    map_ptr = reinterpret_cast<int64_t>(mapping.value().data_ptr());
  }
  // Explicit stream forwarding keeps capture on the caller's PyTorch stream;
  // no allocation, synchronization, or host reads of CUDA tensor data occur.
  tvm::ffi::CUDADeviceGuard guard(device.unwrap().device_id);
  launch(
      is_ag,
      data,
      flags,
      reinterpret_cast<int64_t>(inp.data_ptr()),
      reinterpret_cast<int64_t>(out.data_ptr()),
      reinterpret_cast<int64_t>(ctr.data_ptr()),
      me,
      nvec,
      nmax,
      nblocks,
      nthreads,
      map_ptr,
      nsub,
      sub,
      stream);
}

}  // namespace sglang::hier_dp
