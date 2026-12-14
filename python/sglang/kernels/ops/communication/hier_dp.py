"""CUDA IPC one-shot collectives used by the hierarchical DP communicator.

The runtime owns IPC allocations, peer mappings, permutation tables, and epoch
counters. Calls sharing these resources must be serialized on one CUDA stream;
all peers must launch the same collective sequence and fixed launch geometry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi import Module

MAXR = 8
MAXB = 64
FLAG_BYTES = 4096
IPC_HANDLE_BYTES = 64


@cache_once
def _load_module() -> Module:
    if torch.version.hip is not None or not torch.cuda.is_available():
        raise RuntimeError("Hierarchical DP IPC requires NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 7:
        raise RuntimeError("Hierarchical DP IPC requires SM70 or newer")
    return load_jit(
        "hier_dp",
        cuda_files=["communication/hier_dp.cuh"],
        cuda_wrappers=[
            (name, f"hier_dp::{name}")
            for name in (
                "alloc_buf",
                "free_buf",
                "get_handle",
                "open_handle",
                "close_handle",
                "launch",
                "exchange",
            )
        ],
    )


def hier_dp_exchange(
    is_ag: bool,
    data_ptrs: list[int],
    flag_ptrs: list[int],
    inp: torch.Tensor,
    out: torch.Tensor,
    ctr: torch.Tensor,
    me: int,
    nvec: int,
    nmax: int,
    nblocks: int,
    nthreads: int,
    mapping: torch.Tensor | None = None,
    nsub: int = 0,
    sub: int = 0,
) -> None:
    """Gather bytes or reduce-scatter BF16 with FP32 local accumulation.

    Sizes are in 16-byte vectors. Each peer's data allocation must hold
    ``2 * len(data_ptrs) * nmax`` vectors; flag allocations need ``FLAG_BYTES``.
    If supplied, ``mapping`` must be a permutation of ``range(G * nsub)`` and
    ``nvec == nsub * sub``. Its values are prepared and checked by the runtime,
    not copied to the CPU during graph capture. Reduce-scatter is not NCCL
    bit-exact: it rounds once after each local FP32 sum.
    """
    _load_module().exchange(
        is_ag,
        data_ptrs,
        flag_ptrs,
        inp,
        out,
        ctr,
        me,
        nvec,
        nmax,
        nblocks,
        nthreads,
        mapping,
        nsub,
        sub,
        torch.cuda.current_stream(inp.device).cuda_stream,
    )
