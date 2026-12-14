"""Experimental SM120 BF16 WoA kernels; no production dispatch is installed.

Contract: X[M,8,4096] @ W[8,1024,4096]^T -> Y[M,8,1024].
X may have a padded token stride; Y is token-major contiguous BF16. All
products/partial sums accumulate in FP32 and only the final output rounds to
BF16. This does not promise bitwise identity with cuBLAS's reduction ordering.

The caller must select a configuration from measured correctness/performance
evidence. There is deliberately no autotuning, environment override, or hidden
default winner here. All GPU work remains on the caller's current stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class WoaConfig:
    block_m: int
    block_n: int
    block_k: int
    split_k: int = 1
    num_warps: int = 4
    num_stages: int = 3
    unroll: bool = False

    @property
    def name(self) -> str:
        return (
            f"m{self.block_m}n{self.block_n}k{self.block_k}"
            f"s{self.split_k}w{self.num_warps}p{self.num_stages}"
            f"u{int(self.unroll)}"
        )

    def validate(self) -> None:
        if self.block_m not in (16, 32, 64, 128):
            raise ValueError("block_m must be 16, 32, 64, or 128")
        if self.block_n not in (32, 64, 128):
            raise ValueError("block_n must be 32, 64, or 128")
        if self.block_k not in (32, 64, 128):
            raise ValueError("block_k must be 32, 64, or 128")
        if self.split_k not in (1, 2, 4, 8, 16):
            raise ValueError("unsupported split_k")
        if 4096 % (self.block_k * self.split_k):
            raise ValueError("split_k * block_k must divide 4096")
        if self.num_warps not in (4, 8):
            raise ValueError("num_warps must be 4 or 8")
        if self.num_stages not in (1, 2, 3, 4):
            raise ValueError("num_stages must be between 1 and 4")


def candidate_configs(m: int, *, extended: bool = False) -> list[WoaConfig]:
    """Bounded sweep, preferring a single M tile to avoid rereading W.

    The 64 MiB G8 weights exceed many L2 configurations. A full-M tile reads
    each element once regardless of split-K, whereas several M tiles reread W.
    Splitting K increases CTA count without adding weight bytes, at the cost
    of a second launch and FP32 partial-buffer traffic. Include unsplit control.
    """
    if not 1 <= m <= 96:
        raise ValueError("validated workload scope is 1 <= M <= 96")
    if m > 48:
        return [WoaConfig(bm, bn, bk) for bm in (64, 128)
                for bn in (32, 64) for bk in (64, 128)]
    bm = max(16, triton.next_power_of_2(m))
    specs = [
        (bm, 32, 64, 1, 4, 3),
        (bm, 32, 128, 1, 4, 3),
        (bm, 64, 64, 1, 4, 3),
        (bm, 64, 128, 1, 4, 3),
        (bm, 32, 64, 2, 4, 3),
        (bm, 32, 128, 2, 4, 3),
        (bm, 64, 64, 2, 4, 3),
        (bm, 64, 128, 2, 4, 3),
        (bm, 64, 64, 4, 4, 3),
        (bm, 64, 128, 4, 4, 3),
        (bm, 64, 128, 8, 4, 3),
        (bm, 128, 64, 2, 4, 3),
        (bm, 128, 64, 4, 4, 3),
        (bm, 128, 128, 4, 8, 3),
        (16, 64, 128, 4, 4, 3),
        (16, 64, 128, 8, 4, 3),
        (32, 64, 128, 4, 4, 3),
    ]
    if extended:
        specs += [
            (bm, 32, 128, 4, 4, 3),
            (bm, 64, 32, 4, 4, 3),
            (bm, 64, 128, 16, 4, 2),
            (bm, 64, 128, 4, 4, 2),
            (bm, 64, 128, 4, 4, 4),
            (bm, 64, 128, 4, 8, 3),
            (bm, 128, 128, 2, 8, 3),
            (bm, 128, 128, 8, 8, 3),
        ]
    result = list(dict.fromkeys(WoaConfig(*spec) for spec in specs))
    # Optional full compile-time unrolling for already short split-K loops.
    if extended:
        result += [WoaConfig(bm, 64, 128, sk, 4, 3, True) for sk in (4, 8)]
    return result


@triton.jit
def _woa_gemm(
    X, W, OUT,
    M: tl.constexpr,
    SX: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    UNROLL: tl.constexpr,
):
    # Grid groups are independent, and split-K partitions K contiguously.
    tile, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    N_TILES: tl.constexpr = 1024 // BN
    mi = (tile // N_TILES) * BM + tl.arange(0, BM)
    ni = (tile % N_TILES) * BN + tl.arange(0, BN)
    ki = split * (4096 // SPLIT_K) + tl.arange(0, BK)
    x_ptr = X + mi[:, None] * SX + group * 4096 + ki[None, :]
    w_ptr = W + (group * 1024 + ni[None, :]) * 4096 + ki[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    K_STEPS: tl.constexpr = 4096 // (SPLIT_K * BK)
    if UNROLL:
        for step in tl.static_range(K_STEPS):
            x = tl.load(x_ptr + step * BK, mi[:, None] < M, 0)
            w = tl.load(w_ptr + step * BK)
            acc = tl.dot(x, w, acc)
    else:
        # Compile-time trip count with pipelining, without giant source unroll.
        for step in range(K_STEPS):
            x = tl.load(x_ptr + step * BK, mi[:, None] < M, 0)
            w = tl.load(w_ptr + step * BK)
            acc = tl.dot(x, w, acc)
    # Both Y and each partial slice are token-major. No atomic update and no
    # per-split BF16 rounding: reduction order is fixed on every invocation.
    offsets = ((split * M + mi[:, None]) * 8 + group) * 1024 + ni[None, :]
    tl.store(OUT + offsets, acc, mi[:, None] < M)


@triton.jit
def _woa_reduce(
    P, Y, E: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLIT_K)
    v = tl.load(P + splits[:, None] * E + offsets[None, :], offsets[None, :] < E, 0)
    # tl.sum of FP32 partials; store performs exactly one BF16 conversion.
    tl.store(Y + offsets, tl.sum(v, axis=0), offsets < E)


def allocate_workspace(x: torch.Tensor, config: WoaConfig) -> Optional[torch.Tensor]:
    """Allocate per-call/per-graph scratch; never share concurrently in streams."""
    config.validate()
    if config.split_k == 1 or x.shape[0] == 0:
        return None
    return torch.empty(
        (config.split_k, x.shape[0], 8, 1024), device=x.device, dtype=torch.float32
    )


def wo_a_bf16_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    config: WoaConfig,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch one explicit candidate; caller owns architecture/mode dispatch.

    Scope includes M=0 for empty-rank shape safety and M=1..96 for all nominal
    DP8/EP8 local-BS<=16 decode/verify rows. M means rows, not request BS.
    Passing preallocated output/workspace makes timed allocation policy clear.
    """
    config.validate()
    if x.ndim != 3 or x.shape[1:] != (8, 4096) or not 0 <= x.shape[0] <= 96:
        raise ValueError("expected X[M,8,4096], 0 <= M <= 96")
    if weight.shape != (8, 1024, 4096) or not weight.is_contiguous():
        raise ValueError("expected contiguous W[8,1024,4096]")
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("X and W must both be BF16")
    if not x.is_cuda or x.device != weight.device:
        raise ValueError("X and W must share a CUDA device")
    if x.stride(2) != 1 or x.stride(1) != 4096 or x.stride(0) < 8 * 4096:
        raise ValueError("X must have dense groups/K and non-overlapping token stride")
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, 8, 1024), device=x.device, dtype=torch.bfloat16)
    elif (
        out.shape != (m, 8, 1024)
        or out.dtype != torch.bfloat16
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError("invalid token-major BF16 output")
    if m == 0:
        return out
    if config.split_k == 1:
        destination = out
    else:
        if workspace is None:
            workspace = allocate_workspace(x, config)
        if (
            workspace.shape != (config.split_k, m, 8, 1024)
            or workspace.dtype != torch.float32
            or workspace.device != x.device
            or not workspace.is_contiguous()
        ):
            raise ValueError("invalid FP32 split-K workspace")
        destination = workspace
    grid = (triton.cdiv(m, config.block_m) * (1024 // config.block_n), 8, config.split_k)
    _woa_gemm[grid](
        x, weight, destination, m, x.stride(0),
        config.block_m, config.block_n, config.block_k, config.split_k, config.unroll,
        num_warps=config.num_warps, num_stages=config.num_stages,
    )
    if config.split_k != 1:
        _woa_reduce[(triton.cdiv(m * 8192, 256),)](
            workspace, out, m * 8192, config.split_k, 256, num_warps=4
        )
    return out
