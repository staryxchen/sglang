/**
 * SM120 row exchange over the NIC (host + device): every rank fetches the rows it needs of a table that is sharded over the
 * ranks, point to point, in one kernel. The window, the device communicator and the GIN resources come from the MegaMoE
 * transport session (sm120_fp4_mega_moe_gin.cu); the kernel follows the MegaMoE kernel's use of the NCCL Device API (ncclGin
 * put with a signal add at the destination, readSignal summed over the contexts).
 *
 * Why: the collective way (all-gather the ids, every rank looks up its rows for ALL ranks' ids, reduce-scatter) moves
 * world x the useful bytes, all but 1 / world of them zeros, and takes two rings' latency. Here a rank sends each owner the
 * ids it needs from it and gets exactly those rows back: two hops, and only useful bytes.
 *
 * lookup(...) launches one kernel of `world` CTAs on the current stream (usable inside a CUDA graph). CTA w of rank r handles
 * the pair (r, w), nothing is shared between CTAs:
 *   1. request: the ids of r that w owns, in order, into r's slot for w [count, ids...] (their positions in a scratch
 *      list); one put to w's slot for r
 *      (signal sig + r at w). The ids r owns itself go straight to its own slot.
 *   2. serve: wait for w's request (signal sig + w), copy the rows w asked for from this rank's shard into the slot for w,
 *      one put of exactly those rows (signal sig + world + r at w).
 *   3. receive: wait for w's rows (signal sig + world + w) and copy them to the output at the positions of their ids.
 * A row is `w0 + w1` 8-byte words read from two arrays of this rank's shard (src0: w0 words per row, src1: w1 words per row;
 * the Engram tables: fp8 codes and block-scale bytes); ids outside this rank's shard come out as zero rows (they are never
 * asked for when the bounds are right). Output rows whose id no rank owns are left as they were (the caller zeroes).
 * wide_loads: read src0 16 bytes at a time when it can be (fewer loads: they are PCIe requests when the shard is host memory).
 * seen [2][world] uint64 on the device counts the puts received from every peer; err [1] int32 is set when a peer does not
 * show up within kSpinNs. stamps (optional, [world][6] int64): globaltimer at entry, request posted, request arrived, rows
 * posted, rows arrived, done, per CTA.
 */
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>

// GIN code is device-pass only: NCCL's device headers do not compile in nvcc's host pass
#if defined(__CUDA_ARCH__)
#define SM120_XCH_DEVICE 1
#include <nccl_device.h>
#else
#define SM120_XCH_DEVICE 0
#endif

namespace {

constexpr int kMaxWorld = 32;
constexpr int kThreads = 1024;  // per CTA; every loop over rows is spread over them (a thread waits for each of its loads)
constexpr uint64_t kSpinNs = 30000000000ull;

struct Args {
    const void *comm;                 // ncclDevComm const * (device memory)
    void *win;                        // ncclWindow_t of the window
    const long long *ids;             // [n] global row ids this rank needs
    const long long *bounds;          // [world][2]: first row and end row of every rank's shard
    unsigned long long *seen;         // [2][world]: requests / row sets received from each peer so far
    int *err;
    int *idx;                         // scratch [world][cap]: position in ids of the j-th id asked of each rank
    long long *stamps;                // [world][6] or null
    long long *req_out, *req_in;      // window: [world][cap + 1] (count, ids)
    unsigned long long *row_out, *row_in;  // window: [world][cap][w0 + w1] words
    unsigned long long *out;          // [n][w0 + w1] words
    const unsigned long long *src0, *src1;  // this rank's shard
    size_t off_req_out, off_req_in, off_row_out, off_row_in;  // offsets of the four regions in the window
    int n, cap, w0, w1;
    int nctx, world, rank, sig;
    int wide;                         // src0 is read 16 bytes at a time (w0 even, src0 16-byte aligned)
};

__device__ __forceinline__ uint64_t gtime() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

#if SM120_XCH_DEVICE
__device__ __forceinline__ void wait_signal(const Args &a, int sig, unsigned long long *seen) {
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(a.comm);
    const unsigned long long target = *seen + 1;
    const uint64_t t0 = gtime();
    while (true) {
        unsigned long long v = 0;
        for (int x = 0; x < a.nctx; ++x) v += ncclGin(c, x).readSignal(static_cast<ncclGinSignal_t>(sig));
        if (static_cast<long long>(v - target) >= 0) break;
        if (gtime() - t0 > kSpinNs) {
            atomicExch(a.err, 1);
            break;
        }
    }
    *seen = target;
}
#endif

__global__ void xch_lookup_kernel(Args a) {
#if SM120_XCH_DEVICE
    __shared__ int s_warp[kThreads / 32 + 1];
    const int w = blockIdx.x, t = threadIdx.x, T = blockDim.x;
    const bool self = w == a.rank;
    const ncclDevComm &c = *static_cast<const ncclDevComm *>(a.comm);
    const ncclWindow_t win = static_cast<ncclWindow_t>(a.win);
    const int rbw = a.w0 + a.w1;
    long long *st = a.stamps ? a.stamps + w * 6 : nullptr;
    if (st && t == 0) st[0] = static_cast<long long>(gtime());

    // 1. request: this rank's ids that w owns, compacted in order
    const long long lo = a.bounds[2 * w], hi = a.bounds[2 * w + 1];
    const int chunk = (a.n + T - 1) / T;
    const int i0 = min(t * chunk, a.n), i1 = min(i0 + chunk, a.n);
    int mine = 0;
    for (int i = i0; i < i1; ++i) {
        const long long id = a.ids[i];
        mine += (id >= lo && id < hi);
    }
    int incl = mine;  // prefix sum over the threads: a scan inside the warp, then over the warps
    const int lane = t & 31, warp = t >> 5;
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, incl, off);
        if (lane >= off) incl += up;
    }
    if (lane == 31) s_warp[warp + 1] = incl;
    __syncthreads();
    if (t == 0) {
        s_warp[0] = 0;
        for (int k = 1; k <= T / 32; ++k) s_warp[k] += s_warp[k - 1];
    }
    __syncthreads();
    const int base = s_warp[warp] + incl - mine, total = s_warp[T / 32];
    long long *req = (self ? a.req_in : a.req_out) + static_cast<size_t>(w) * (a.cap + 1);
    int *ix = a.idx + static_cast<size_t>(w) * a.cap;
    for (int i = i0, j = base; i < i1; ++i) {
        const long long id = a.ids[i];
        if (id >= lo && id < hi) {
            req[1 + j] = id;
            ix[j++] = i;
        }
    }
    if (t == 0) req[0] = total;
    __threadfence_system();  // the NIC reads what a put sends from this GPU's memory: every writer fences first
    __syncthreads();
    if (!self && t == 0)
        ncclGin(c, w % a.nctx)
            .put(ncclTeamWorld(c), w, win, a.off_req_in + static_cast<size_t>(a.rank) * (a.cap + 1) * 8, win,
                 a.off_req_out + static_cast<size_t>(w) * (a.cap + 1) * 8, static_cast<size_t>(total + 1) * 8,
                 ncclGin_WeakSignalAdd{ncclGinSignal_t(a.sig + a.rank), uint64_t(1)});
    if (st && t == 0) st[1] = static_cast<long long>(gtime());

    // 2. serve: the rows w asked this rank for
    if (!self) {
        if (t == 0) wait_signal(a, a.sig + w, a.seen + w);
        __syncthreads();
    }
    if (st && t == 0) st[2] = static_cast<long long>(gtime());
    const long long *asked = a.req_in + static_cast<size_t>(w) * (a.cap + 1);
    const int cnt = static_cast<int>(min(max(asked[0], 0ll), static_cast<long long>(a.cap)));
    const long long my_lo = a.bounds[2 * a.rank], my_rows = a.bounds[2 * a.rank + 1] - my_lo;
    unsigned long long *dst = (self ? a.row_in : a.row_out) + static_cast<size_t>(w) * a.cap * rbw;
    if (a.wide) {
        // the shard may be host memory (registered, read at its host address): every load is a request over PCIe, so the
        // rows are read in as few loads as there are: 16 bytes at a time. The slot's rows are only 8-byte aligned: two stores
        const int u0 = a.w0 / 2, units = u0 + a.w1;
        for (int k = t; k < cnt * units; k += T) {
            const int j = k / units, x = k - j * units;
            const long long local = asked[1 + j] - my_lo;
            const bool own = local >= 0 && local < my_rows;
            unsigned long long *d = dst + static_cast<size_t>(j) * rbw;
            if (x < u0) {
                uint4 v = make_uint4(0, 0, 0, 0);
                if (own) v = *reinterpret_cast<const uint4 *>(a.src0 + local * a.w0 + 2 * x);
                d[2 * x] = static_cast<unsigned long long>(v.x) | (static_cast<unsigned long long>(v.y) << 32);
                d[2 * x + 1] = static_cast<unsigned long long>(v.z) | (static_cast<unsigned long long>(v.w) << 32);
            } else {
                d[a.w0 + (x - u0)] = own ? a.src1[local * a.w1 + (x - u0)] : 0ull;
            }
        }
    } else {
        for (int k = t; k < cnt * rbw; k += T) {
            const int j = k / rbw, x = k - j * rbw;
            const long long local = asked[1 + j] - my_lo;
            unsigned long long v = 0;
            if (local >= 0 && local < my_rows) v = x < a.w0 ? a.src0[local * a.w0 + x] : a.src1[local * a.w1 + (x - a.w0)];
            dst[static_cast<size_t>(j) * rbw + x] = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    if (!self && t == 0)
        ncclGin(c, w % a.nctx)
            .put(ncclTeamWorld(c), w, win, a.off_row_in + static_cast<size_t>(a.rank) * a.cap * rbw * 8, win,
                 a.off_row_out + static_cast<size_t>(w) * a.cap * rbw * 8, static_cast<size_t>(max(cnt, 1)) * rbw * 8,
                 ncclGin_WeakSignalAdd{ncclGinSignal_t(a.sig + a.world + a.rank), uint64_t(1)});
    if (st && t == 0) st[3] = static_cast<long long>(gtime());

    // 3. receive: w's rows for this rank, to the positions of their ids
    if (!self) {
        if (t == 0) wait_signal(a, a.sig + a.world + w, a.seen + a.world + w);
        __syncthreads();
    }
    if (st && t == 0) st[4] = static_cast<long long>(gtime());
    const unsigned long long *got = a.row_in + static_cast<size_t>(w) * a.cap * rbw;
    for (int k = t; k < total * rbw; k += T) {
        const int j = k / rbw, x = k - j * rbw;
        a.out[static_cast<size_t>(ix[j]) * rbw + x] = got[static_cast<size_t>(j) * rbw + x];
    }
    __syncthreads();
    if (st && t == 0) st[5] = static_cast<long long>(gtime());
#endif
}

void check(bool ok, const char *what) { TORCH_CHECK(ok, "sm120_row_xch: ", what); }

}  // namespace

// base: the window's address on this rank; off_*: offsets of the four regions; src0 / src1: addresses of this rank's shard
// (words0 / words1 8-byte words per row)
void xch_lookup(int64_t comm, int64_t win, int64_t nctx, int64_t world, int64_t rank, int64_t sig, torch::Tensor ids,
                torch::Tensor bounds, torch::Tensor seen, torch::Tensor err, torch::Tensor idx, int64_t base, int64_t off_req_out,
                int64_t off_req_in, int64_t off_row_out, int64_t off_row_in, int64_t cap, int64_t src0, int64_t words0,
                int64_t src1, int64_t words1, torch::Tensor out, torch::Tensor stamps, bool wide_loads) {
    check(world >= 1 && world <= kMaxWorld && rank >= 0 && rank < world && nctx >= 1, "world / rank / contexts out of range");
    check(ids.is_cuda() && ids.is_contiguous() && ids.scalar_type() == torch::kInt64 && ids.dim() == 1 && ids.numel() <= cap,
          "ids: [n <= cap] int64 on the device");
    check(bounds.is_cuda() && bounds.is_contiguous() && bounds.scalar_type() == torch::kInt64 && bounds.numel() == world * 2,
          "bounds: [world][2] int64 on the device");
    check(seen.is_cuda() && seen.is_contiguous() && seen.scalar_type() == torch::kInt64 && seen.numel() == world * 2,
          "seen: [2][world] int64 on the device");
    check(err.is_cuda() && err.scalar_type() == torch::kInt32 && err.numel() == 1, "err: [1] int32 on the device");
    check(idx.is_cuda() && idx.is_contiguous() && idx.scalar_type() == torch::kInt32 && idx.numel() == world * cap,
          "idx: [world][cap] int32 on the device");
    const int64_t rbw = words0 + words1;
    check(words0 >= 1 && words1 >= 0 && src0 % 8 == 0 && src1 % 8 == 0, "row: 8-byte words from 8-byte aligned arrays");
    check(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kUInt8 && out.numel() == ids.numel() * rbw * 8 &&
              reinterpret_cast<int64_t>(out.data_ptr()) % 8 == 0,
          "out: [n][row bytes] uint8 on the device");
    const bool st = stamps.defined() && stamps.numel() > 0;
    check(!st || (stamps.is_cuda() && stamps.is_contiguous() && stamps.scalar_type() == torch::kInt64 && stamps.numel() == world * 6),
          "stamps: [world][6] int64 on the device");
    auto *b = reinterpret_cast<unsigned char *>(base);
    Args a{reinterpret_cast<const void *>(comm),
           reinterpret_cast<void *>(win),
           reinterpret_cast<const long long *>(ids.data_ptr()),
           reinterpret_cast<const long long *>(bounds.data_ptr()),
           reinterpret_cast<unsigned long long *>(seen.data_ptr()),
           reinterpret_cast<int *>(err.data_ptr()),
           reinterpret_cast<int *>(idx.data_ptr()),
           st ? reinterpret_cast<long long *>(stamps.data_ptr()) : nullptr,
           reinterpret_cast<long long *>(b + off_req_out),
           reinterpret_cast<long long *>(b + off_req_in),
           reinterpret_cast<unsigned long long *>(b + off_row_out),
           reinterpret_cast<unsigned long long *>(b + off_row_in),
           reinterpret_cast<unsigned long long *>(out.data_ptr()),
           reinterpret_cast<const unsigned long long *>(src0),
           reinterpret_cast<const unsigned long long *>(src1),
           static_cast<size_t>(off_req_out),
           static_cast<size_t>(off_req_in),
           static_cast<size_t>(off_row_out),
           static_cast<size_t>(off_row_in),
           int(ids.numel()),
           int(cap),
           int(words0),
           int(words1),
           int(nctx),
           int(world),
           int(rank),
           int(sig),
           int(words0 % 2 == 0 && src0 % 16 == 0 && wide_loads)};
    xch_lookup_kernel<<<static_cast<unsigned>(world), kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(a);
    check(cudaGetLastError() == cudaSuccess, "launch of the lookup kernel failed");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("lookup", &xch_lookup); }
