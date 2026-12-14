# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""DeepSeek-V4.1 Engram under DP attention with TP-sharded tables: fetch the rows point to point over the NIC.

The stock lookup is three collectives' worth of work per Engram layer, all on the decode step's critical path: an
all-gather of every rank's row ids, a lookup on every rank for the ids of ALL ranks (dequantized to bf16), and a
reduce-scatter that hands each rank its own tokens' rows. Exactly one rank owns a row, so all but 1 / ranks of what the
reduce-scatter moves are zeros (37.7 MB of bf16 per rank at EP32 with 96 tokens per rank, for 0.6 MB of stored rows), and
both collectives take a ring's latency (about 0.2 ms and 1.2 ms on 4 nodes of RTX PRO 5000).

With SGLANG_SM120_ENGRAM_P2P_EXCHANGE=1 a rank asks each owner for exactly the rows it needs and gets them back, two hops
over the NIC inside one kernel (`sglang.kernels.ops.moe.sm120_megamoe.sm120_row_xch`, or an external
`SGLANG_SM120_MEGA_MOE_DIR/deep_gemm/mega/sm120_row_xch.py` override, which reuses the
MegaMoE kernel's NIC session): no all-gather, no lookup for other ranks' ids that this rank does not own, no
reduce-scatter. The rows travel as stored (fp8 e4m3 codes and e8m0 block-scale bytes, dim + dim / 32 bytes per row) and
only this rank's rows are dequantized here, with the arithmetic of the stock gather kernel (fp32(code) * 2**(e - 127),
rounded once to bf16): the same bf16 values (a negative zero keeps its sign here; the stock path's float sum turns it
into +0).

Used when the batch takes the stock reduce-scatter (DP MAX_LEN padding with every rank holding the same number of
tokens) and a rank needs at most SGLANG_SM120_ENGRAM_P2P_MAX_ROWS rows (tokens x hash columns; default 4096); other
batches (prefill chunks) keep the collective path. The first lookup of each table sets the exchange up (collective, never
inside a CUDA graph capture).
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from typing import Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# e8m0 has no zero: the exponent byte 0 encodes 2**-127 (as in engram_gather).
_E8M0_ZERO = 2.0**-127
_EXCHANGE: dict = {}
_LOGGED: set = set()


@triton.jit
def _engram_dequant_raw_kernel(
    raw_addr,
    out_ptr,
    DIM: tl.constexpr,
    NS: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, DIM)
    w = raw_addr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    s = raw_addr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    vals = tl.load(w + row * (DIM + NS) + offs).to(tl.float32)
    exps = tl.load(s + row * (DIM + NS) + DIM + offs // BLK).to(tl.int32)
    # 2**(e - 127) from the exponent bits: exact, no exp2 rounding or denormal flush
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, E8M0_ZERO, scale)
    tl.store(out_ptr + row * DIM + offs, (vals * scale).to(tl.bfloat16))


def engram_dequant_raw(raw: torch.Tensor, dim: int, block_size: int) -> torch.Tensor:
    """[N, dim + dim // block_size] uint8 rows as stored -> [N, dim] bf16."""
    ns = dim // block_size
    n = raw.shape[0]
    assert raw.is_contiguous() and raw.dtype == torch.uint8 and raw.shape[1] == dim + ns, tuple(raw.shape)
    out = torch.empty((n, dim), dtype=torch.bfloat16, device=raw.device)
    if n:
        _engram_dequant_raw_kernel[(n,)](raw.data_ptr(), out, DIM=dim, NS=ns, BLK=block_size, E8M0_ZERO=_E8M0_ZERO)
    return out


def _row_xch():
    root = os.environ.get("SGLANG_SM120_MEGA_MOE_DIR", "").strip()
    if root:
        name = "sm120_row_xch"
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, os.path.join(root, "deep_gemm", "mega", name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]
    from sglang.kernels.ops.moe.sm120_megamoe import sm120_row_xch

    return sm120_row_xch


def _available() -> bool:
    root = os.environ.get("SGLANG_SM120_MEGA_MOE_DIR", "").strip()
    if root:
        return os.path.isfile(os.path.join(root, "deep_gemm", "mega", "sm120_row_xch.py"))
    return importlib.util.find_spec("sglang.kernels.ops.moe.sm120_megamoe.sm120_row_xch") is not None


def _setup(embedding, group, width: int, cap: int, device):
    """Collective over the TP group, once per table: every rank's shard bounds and whether every rank can take part.
    Returns (exchange, bounds [ranks, 2], weight address, scale address) or False."""
    import torch.distributed as dist

    world = group.size()
    weight_ptr, scale_ptr = (int(p) for p in embedding._table_ptrs()) if embedding.rows else (0, 0)
    ok = _available() and weight_ptr % 8 == 0 and scale_ptr % 8 == 0 and 1 < world <= 32
    mine = torch.tensor(
        [embedding.row_start, embedding.row_start + embedding.rows, int(ok)], dtype=torch.int64, device=device
    )
    gathered = torch.empty(world * 3, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered, mine, group=group)
    gathered = gathered.view(world, 3)
    if not bool(gathered[:, 2].all()):
        logger.warning("SM120 Engram: the point-to-point row exchange is not available on every rank; collective path")
        return False
    key = (id(group), width, cap)
    if key not in _EXCHANGE:
        from sglang.srt.layers.moe.mega_moe_sm120 import sm120_fp4

        _EXCHANGE[key] = _row_xch().Sm120RowExchange(sm120_fp4(), group, width, cap)
        logger.info(
            "SM120 Engram: point-to-point row exchange over the NIC (%s), up to %d rows of %d bytes per rank, window %.0f MB",
            _EXCHANGE[key].gin_name, cap, width, _EXCHANGE[key].window_bytes / 1e6,
        )
    return _EXCHANGE[key], gathered[:, :2].contiguous(), weight_ptr, scale_ptr


def sm120_engram_p2p_lookup(embedding, indices: torch.Tensor, forward_batch) -> Optional[torch.Tensor]:
    """The DP-sharded Engram lookup with the rows fetched point to point: this rank's rows [*indices.shape, dim] bf16, or
    None when the caller should run the collective path (switch off, or a batch this path does not take)."""
    if os.environ.get("SGLANG_SM120_ENGRAM_P2P_EXCHANGE", "0") != "1":
        return None
    from sglang.kernels.ops.attention.dsv4.torch_quant import FP8_BLOCK_SIZE
    from sglang.srt.layers.dp_attention import get_global_dp_buffer_len
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import is_hip

    dim = embedding.dim
    scale_bytes = dim // FP8_BLOCK_SIZE
    width = dim + scale_bytes
    cap = int(os.environ.get("SGLANG_SM120_ENGRAM_P2P_MAX_ROWS", "4096"))
    num = indices.numel()
    padding = forward_batch.dp_padding_mode
    # every condition below is the same on all ranks of a step (the stock reduce-scatter needs that too)
    if (
        is_hip()
        or not indices.is_cuda
        or dim % FP8_BLOCK_SIZE
        or dim % 8
        or scale_bytes % 8
        or num == 0
        or num > cap
        or padding is None
        or not padding.is_max_len()
        or embedding.tp_size != get_parallel().attn_dp_size
        or get_global_dp_buffer_len() != embedding.tp_size * indices.shape[0]
    ):
        return None
    state = getattr(embedding, "_sm120_p2p", None)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None  # set up by the first lookup outside a capture
        group = get_parallel().tp_group.device_group
        if group.size() != embedding.tp_size:
            state = False
        else:
            state = _setup(embedding, group, width, cap, indices.device)
        embedding._sm120_p2p = state
    if state is False:
        return None
    exchange, bounds, weight_ptr, scale_ptr = state
    ids = indices.reshape(-1)
    if ids.dtype != torch.int64:
        ids = ids.to(torch.int64)
    raw = exchange.lookup(ids.contiguous(), bounds, weight_ptr, dim, scale_ptr, scale_bytes)
    out = engram_dequant_raw(raw, dim, FP8_BLOCK_SIZE)
    if "on" not in _LOGGED:
        _LOGGED.add("on")
        logger.info("SM120 Engram: rows fetched point to point: %d rows x %d bytes per rank per lookup", num, width)
    return out.view(*indices.shape, dim)
