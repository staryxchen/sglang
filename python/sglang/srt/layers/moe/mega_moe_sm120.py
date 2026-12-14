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
"""SM120 (RTX PRO 6000 / 6000D) Mega-MoE for decode: MXFP4 experts x MXFP8 activations.

With SGLANG_SM120_MEGA_MOE=1 and SGLANG_SHARED_EXPERT_TP1=1, attention DP and MoE EP over the FlashInfer CUTLASS
MXFP4 backend (--moe-a2a-backend none --moe-runner-backend flashinfer_mxfp4), a
MoE call whose largest per-rank token count is at most
SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK runs `fp4_mega_moe_sm120`
(megamoe_basedondeepgemm, format 'w4a8_rm') on this rank's tokens: one persistent
kernel that quantizes them, pushes them over PCIe P2P to the experts' ranks, runs
FC1 + SwiGLU + FC2 there and combines the partials back here. Larger calls take
the configured path. The kernel reads the FP4 weights FlashInfer holds (the
checkpoint's row-major layout) and keeps its own copy of the UE8M0 scales. With SGLANG_SM120_MEGA_MOE_PACKED=1 the main
model's weights move to the kernel's packed 'w4a8' layout at load (in place, ~12% faster decode MoE); FlashInfer's
calls then read a layer's row-major weights rebuilt into one shared scratch buffer (~1.4 ms per layer). The
module `sm120_fp4` is loaded from the vendored `sglang.kernels.ops.moe.sm120_megamoe`
package by default (or from `SGLANG_SM120_MEGA_MOE_DIR` when explicitly set to an
external megamoe_basedondeepgemm checkout); its torch extension builds on first use.

Kernel format per MoE (W4A4): SGLANG_SM120_MEGA_MOE_FMT for the main model's MoE and SGLANG_SM120_MEGA_MOE_DRAFT_FMT for a
draft model's, default 'w4a8_rm' (above: MXFP4 weights x MXFP8 activations). With one of the kernel's MXFP4 formats ('mxfp4';
'mxfp4_m': the kernel of the repo's main branch) the kernel quantizes the FC1 / FC2 inputs to MXFP4 (E2M1 values, a UE8M0
scale per 32) instead of MXFP8: one tensor-core instruction covers 64 inputs instead of 32 and a dispatched token row is half
the bytes. The weights, the bf16 partial rows and the combine are unchanged. Every MoE layer's result changes (coarser
activations), so the default stays W4A8.
These formats read the weights in the kernel's packed layout: at load a packed copy of this rank's experts is built next to
the row-major weights FlashInfer keeps (the same bytes again: +17.7 MB per local expert of DeepSeek-V4.1-Flash), and under
dynamic EPLB it is registered as an expert parameter so that it moves with them. The scale copies are the same as for W4A8.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from typing import Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_FMT = "w4a8_rm"
_PACKED_FMT = "w4a8"
_SCRATCH: dict = {}  # (W13 shape, W2 shape) -> row-major scratch for FlashInfer's calls on packed layers
_LOGGED = set()
_SLOTS: dict = {}  # (experts, top-k) -> buffer slot, in build order (the main model, then a draft model's MoE)
_MODULE = None
_BUFFER: dict = {}


def _dynamic_eplb() -> bool:
    """True when the server runs SGLang's dynamic EPLB (--enable-eplb): placements change at run time."""
    try:
        from sglang.srt.runtime_context import get_exec

        return bool(get_exec().moe.enable_eplb)
    except Exception:
        return False


def _install_eplb_dtype_shim() -> None:
    """Dynamic EPLB sends each moved expert's slice of every expert parameter to its new GPU with torch.distributed,
    which rejects the 8-bit float dtypes (E8M0) the MXFP4 loader keeps the block scales in. The tensors EPLB moves are listed
    by get_moe_weights of the MoE module; this wraps it so that such tensors are handed over as uint8 views of the same memory
    (same bytes, same shape), which EPLB can send and write in place."""
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    def wrap(cls):
        orig = cls.__dict__.get("get_moe_weights")
        if orig is not None and not getattr(orig, "_sm120_eplb_shim", False):
            def get_moe_weights(self, _orig=orig):
                return [t.view(torch.uint8) if str(t.dtype).startswith("torch.float8") else t for t in _orig(self)]

            get_moe_weights._sm120_eplb_shim = True
            cls.get_moe_weights = get_moe_weights
        for sub in cls.__subclasses__():
            wrap(sub)

    wrap(DeepseekV2MoE)


_DYN_LOGGED = set()  # which dynamic-EPLB adaptations have been logged in this process


def sm120_mega_moe_enabled() -> bool:
    return os.environ.get("SGLANG_SM120_MEGA_MOE", "0") == "1"


def sm120_fp4():
    global _MODULE
    if _MODULE is None:
        root = os.environ.get("SGLANG_SM120_MEGA_MOE_DIR", "").strip()
        if root:
            path = os.path.join(root, "deep_gemm", "mega", "sm120_fp4.py")
            spec = importlib.util.spec_from_file_location("sm120_fp4", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["sm120_fp4"] = module  # sm120_fp4_relayout imports it by this name
            spec.loader.exec_module(module)
            _MODULE = module
        else:
            from sglang.kernels.ops.moe.sm120_megamoe import sm120_fp4 as module

            _MODULE = module
    return _MODULE


def _relayout():
    root = os.environ.get("SGLANG_SM120_MEGA_MOE_DIR", "").strip()
    if root:
        if "sm120_fp4_relayout" not in sys.modules:
            sm120_fp4()
            spec = importlib.util.spec_from_file_location(
                "sm120_fp4_relayout", os.path.join(root, "deep_gemm", "mega", "sm120_fp4_relayout.py")
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules["sm120_fp4_relayout"] = module
            spec.loader.exec_module(module)
        return sys.modules["sm120_fp4_relayout"]
    from sglang.kernels.ops.moe.sm120_megamoe import sm120_fp4_relayout

    return sm120_fp4_relayout


def sm120_fused_router(moe) -> bool:
    """SGLANG_SM120_FUSED_ROUTER=1: the kernel routes from the gate logits itself (DeepSeek-V4.1's router: sqrtsoftplus
    via log1p, correction bias, top-k, renormalize, routed scaling, EPLB 'dynamic'), replacing moe_fused_gate and the
    EPLB remap. Not for hash layers, fused shared experts or more than 384 experts."""
    if os.environ.get("SGLANG_SM120_FUSED_ROUTER", "0") != "1" or getattr(moe, "is_hash", False):
        return False
    if _draft_row(moe.experts) is not None:  # the draft placement maps the ids in Python (tensor ops) before the kernel
        return False
    cfg = getattr(getattr(moe, "topk", None), "topk_config", None)
    return (
        cfg is not None
        and cfg.scoring_func == "sqrtsoftplus"
        and getattr(cfg, "sqrtsoftplus_log1p", False)
        and getattr(moe, "num_fused_shared_experts", 0) == 0
        and moe.config.n_routed_experts <= 384
        and moe.gate.e_score_correction_bias is not None
    )


def sm120_router_args(moe, router_logits, input_ids, dispatch_info) -> dict:
    """The in-kernel router's arguments for this layer, as vision_topk / TopK would route: bias_vl for image tokens
    (renormalize + 1e-20), else the zero-sum guard; EPLB: the layer's replicas (int32, cached on the layer)."""
    cfg = moe.topk.topk_config
    bias_vl = getattr(moe.gate, "e_score_correction_bias_vl", None)
    l2p = None
    if dispatch_info is not None:
        l2p = getattr(moe, "_sm120_l2p", None)
        if l2p is None:
            l2p = dispatch_info.partial_logical_to_all_physical_map.to(torch.int32).contiguous()
            moe._sm120_l2p = l2p
        if _dynamic_eplb():
            # Dynamic EPLB rewrites the replica map when it rebalances. The kernel reads this int32 table, so it is
            # refreshed from the live map on every call; inside a CUDA graph the copy is a node of the graph and runs on
            # every replay.
            l2p.copy_(dispatch_info.partial_logical_to_all_physical_map)
    return dict(
        router_logits=router_logits,
        router_bias=moe.gate.e_score_correction_bias,
        router_bias_alt=bias_vl if input_ids is not None else None,
        input_ids=input_ids if bias_vl is not None else None,
        alt_token_id=int(getattr(moe.config, "image_token_id", -1) or -1),
        logical_to_all_physical=l2p,
        renormalize=bool(cfg.renormalize and cfg.top_k > 1),
        renormalize_epsilon=1e-20 if bias_vl is not None else 0.0,
        apply_routed_scaling=bool(cfg.apply_routed_scaling_factor_on_output),
        routed_scaling_factor=float(cfg.routed_scaling_factor or 1.0),
    )

# ---- expert placement for a draft model's MoE (SGLANG_SM120_DRAFT_PLACEMENT=<file> | auto[:<redundant slots>]) ----
# SGLang's expert placement (EPLB) covers the target model only: a draft model's MoE layers (DSPARK: 128 experts, top-3) keep
# their experts in id order, a few per GPU, and the kernel call ends when the busiest GPU is done. With a placement file
# {'physical_to_logical_map': [draft layers, physical slots]} (slot p lives on GPU p // slots-per-GPU; more slots than experts =
# redundant copies of the hot experts) the draft MoE is built with that many slots, each GPU loads the experts of its slots, and
# the router's logical ids are mapped to slots before the kernel call.
# 'auto' needs no file and nothing recorded beforehand: the draft MoE is built with redundant slots (default: one per GPU)
# that start as copies of each GPU's first experts, the draft's own routing is counted at run time, and at every tick of the
# target model's dynamic EPLB (sm120_draft_rebalance, on every rank at the same forward pass) the placement is recomputed
# from those counts and the experts that change place are moved with SGLang's EPLB weight transfer. It follows the workload
# as the target's EPLB does; it needs --enable-eplb (the tick).
_DRAFT_PLACEMENT: list = []  # [physical_to_logical_map or None], filled on first use
_DRAFT_AUTO: dict = {"replicas": 0, "layers": []}  # adaptive placement: redundant slots, the draft MoE layers on it
_DRAFT_AUTO_MAX_LAYERS = 64


def _draft_auto_replicas() -> int:
    value = os.environ.get("SGLANG_SM120_DRAFT_PLACEMENT", "")
    if not value.startswith("auto") or not sm120_mega_moe_enabled():
        return 0
    return int(value.split(":", 1)[1]) if ":" in value else -1  # -1: one redundant slot per GPU


def _draft_placement():
    if not _DRAFT_PLACEMENT:
        path = os.environ.get("SGLANG_SM120_DRAFT_PLACEMENT", "")
        p2l = None
        if path.startswith("auto"):
            return None  # built by sm120_draft_redundant_experts once the draft's expert count is known
        if path and sm120_mega_moe_enabled():
            p2l = torch.load(path, map_location="cpu")["physical_to_logical_map"].long()
            assert p2l.dim() == 2, tuple(p2l.shape)
            logger.info("SM120 MegaMoE: draft placement %s: %d layers, %d slots for %d experts",
                        path, p2l.shape[0], p2l.shape[1], int(p2l.max()) + 1)
        _DRAFT_PLACEMENT.append(p2l)
    return _DRAFT_PLACEMENT[0]


def sm120_draft_redundant_experts(num_logical_experts: int) -> int:
    """How many slots beyond its own experts a draft model's MoE layer is built with (0 without a draft placement)."""
    red = _draft_auto_replicas()
    if red and not _DRAFT_PLACEMENT:
        from sglang.srt.runtime_context import get_parallel

        world = get_parallel().tp_size
        red = world if red < 0 else red
        if not _dynamic_eplb() or num_logical_experts % world or red % world:
            logger.warning("SM120 MegaMoE: adaptive draft placement not used (it needs --enable-eplb and the draft's %d experts "
                           "and %d redundant slots to divide by the %d GPUs)", num_logical_experts, red, world)
            _DRAFT_PLACEMENT.append(None)
        else:
            home, extra = num_logical_experts // world, red // world
            row = [g * home + (j if j < home else (j - home) % home) for g in range(world) for j in range(home + extra)]
            _DRAFT_PLACEMENT.append(torch.tensor([row] * _DRAFT_AUTO_MAX_LAYERS, dtype=torch.long))
            _DRAFT_AUTO["replicas"] = red
            logger.info("SM120 MegaMoE: adaptive draft placement: %d experts + %d redundant slots, %d per GPU; starts in id "
                        "order, recomputed from the draft's routing at every EPLB tick", num_logical_experts, red, home + extra)
    p2l = _draft_placement()
    if p2l is None:
        return 0
    if int(p2l.max()) + 1 != num_logical_experts or p2l.shape[1] < num_logical_experts:
        logger.warning("SM120 MegaMoE: the draft placement is for %d experts, this draft MoE has %d: not used",
                       int(p2l.max()) + 1, num_logical_experts)
        return 0
    return p2l.shape[1] - num_logical_experts


def _draft_row(experts):
    """This layer's slot -> logical expert row if it is a draft MoE layer built on the draft placement, else None."""
    p2l = _draft_placement()
    if p2l is None or getattr(experts, "num_fused_shared_experts", 0) != 0:
        return None
    layer_id = getattr(experts, "layer_id", None)
    if experts.num_experts != p2l.shape[1] or layer_id is None or not 0 <= layer_id < p2l.shape[0]:
        return None
    return p2l[layer_id]


def sm120_draft_physical_ids(experts, logical_expert_id):
    """Weight loading: the global slots that hold logical expert `logical_expert_id` of this layer, or None when the layer
    has no draft placement (the caller then loads as before)."""
    if logical_expert_id is None:
        return None
    row = _draft_row(experts)
    if row is None:
        return None
    return (row == int(logical_expert_id)).nonzero().flatten().tolist()


def _draft_tab_lists(row, world: int, rank: int, width: int):
    """For every logical expert of a draft layer: its slots (padded to `width`, or to the widest when 0), how many it has,
    and its slot on this GPU (-1 when none)."""
    per = len(row) // world
    reps = [[] for _ in range(max(row) + 1)]
    for slot, logical in enumerate(row):
        reps[logical].append(slot)
    assert all(reps), "draft placement: every expert needs at least one slot"
    width = width or max(len(r) for r in reps)
    assert max(len(r) for r in reps) <= width, (max(len(r) for r in reps), width)
    return (
        [r + [r[0]] * (width - len(r)) for r in reps],
        [len(r) for r in reps],
        [next((s for s in r if s // per == rank), -1) for r in reps],
    )


def _draft_place_row(load, world: int, per: int, order: str):
    """One draft layer's slots -> experts from its experts' loads (tokens per expert): the redundant slots go, one at a
    time, to the expert with the highest load per copy (at most one copy per GPU's worth), then the copies are packed onto
    the GPUs heaviest first, each to the least loaded GPU that has a free slot and does not hold that expert yet. Inside a
    GPU the slots follow SGLANG_SM120_SLOT_ORDER as the target's do. Deterministic."""
    e = len(load)
    w = [float(x) for x in load]
    c = [1] * e
    for _ in range(world * per - e):
        cand = [k for k in range(e) if c[k] < world]
        j = max(cand, key=lambda k: (w[k] / c[k], -k))
        c[j] += 1
    items = sorted(((w[k] / c[k], k) for k in range(e) for _ in range(c[k])), key=lambda x: (-x[0], x[1]))
    gpu_load = [0.0] * world
    gpu_items = [[] for _ in range(world)]
    for x, k in items:
        free = [g for g in range(world) if len(gpu_items[g]) < per]
        ok = [g for g in free if k not in gpu_items[g]] or free
        g = min(ok, key=lambda g: (gpu_load[g], g))
        gpu_load[g] += x
        gpu_items[g].append(k)
    tail = [1 + 2 * k for k in range(per // 4)] if order == "tent" else []

    def slots(x):
        if order not in ("asc", "tent"):
            return sorted(x)
        a = sorted(x, key=lambda k: (w[k] / c[k], k))
        return [a[k] for k in range(per) if k not in tail] + [a[k] for k in tail[::-1]]

    return [k for g in range(world) for k in slots(gpu_items[g])]


def _draft_row_imbalance(row, load, world: int) -> float:
    """Busiest GPU over the mean for a placement, with every expert's load shared evenly by its copies."""
    per = len(row) // world
    copies = [0] * len(load)
    for k in row:
        copies[k] += 1
    gpu = [sum(load[k] / copies[k] for k in row[g * per:(g + 1) * per]) for g in range(world)]
    mean = sum(gpu) / world
    return max(gpu) / mean if mean > 0 else 1.0


def _draft_moved_tensors(experts):
    """The per-slot tensors of a draft MoE layer (weights, their scales, the kernel's scale copies and, for a format with
    packed weights, its packed copies), as torch.distributed can send them (8-bit float dtypes as uint8 views of the same
    memory)."""
    n = experts.w13_weight.shape[0]
    seen, out = set(), []
    own = list(getattr(experts, "mega_sm120_scales", ())) + list(getattr(experts, "mega_sm120_weights", None) or ())
    for t in [p.data for _, p in experts.named_parameters()] + own:
        if t.dim() >= 2 and t.shape[0] == n and t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            plain = t.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16,
                                torch.bfloat16, torch.float32, torch.float64)
            out.append(t if plain else t.view(torch.uint8))
    return out


def sm120_draft_rebalance() -> None:
    """The adaptive draft placement's tick, called from the target model's EPLB manager every
    --eplb-rebalance-num-iterations forward passes (every rank at the same pass, outside the forward): sums the ranks'
    draft routing counts, lets rank 0 recompute each draft layer's placement and broadcast it, moves the experts that change
    place (SGLang's EPLB weight transfer) and rewrites the slot tables the next forward reads. A layer keeps its placement
    when the new one would not lower the busiest GPU's load by SGLANG_SM120_DRAFT_REBALANCE_MARGIN (default 3%)."""
    layers = _DRAFT_AUTO["layers"]
    if not layers:
        return
    import time

    import torch.distributed as dist

    from sglang.srt.eplb.expert_location_updater import create_temp_buffers, update_expert_weights_single_layer
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    rank, world = dist.get_rank(), dist.get_world_size()
    assert rank == par.tp_rank, (rank, par.tp_rank)
    order = os.environ.get("SGLANG_SM120_SLOT_ORDER", "")
    margin = float(os.environ.get("SGLANG_SM120_DRAFT_REBALANCE_MARGIN", "0.03"))
    min_pairs = int(os.environ.get("SGLANG_SM120_DRAFT_REBALANCE_MIN_TOKENS", "20000"))
    p2l = _DRAFT_PLACEMENT[0]
    start = time.time()
    report = []
    for experts in layers:
        count = experts._sm120_draft_cnt
        total = count.clone()
        dist.all_reduce(total)
        count.zero_()
        old = p2l[experts.layer_id].tolist()
        new_row = torch.tensor(old, dtype=torch.int64, device=count.device)
        if rank == 0:
            load = total.tolist()
            if sum(load) >= min_pairs:
                cand = _draft_place_row(load, world, len(old) // world, order)
                before, after = _draft_row_imbalance(old, load, world), _draft_row_imbalance(cand, load, world)
                if before > after * (1 + margin):
                    new_row = torch.tensor(cand, dtype=torch.int64, device=count.device)
                report.append("layer %d: %d tokens, busiest GPU / mean %.2f -> %.2f%s" % (
                    experts.layer_id, sum(load), before, after, "" if before > after * (1 + margin) else " (kept)"))
        dist.broadcast(new_row, src=0)
        new = new_row.tolist()
        if new == old:
            continue
        weights = _draft_moved_tensors(experts)
        update_expert_weights_single_layer(
            routed_experts_weights=weights,
            temp_buffers=create_temp_buffers(weights),
            old_physical_to_logical_map=old,
            new_physical_to_logical_map=new,
            num_local_physical_experts=len(old) // world,
            num_gpu_per_node=world // par.nnodes,
            rank=rank,
            world_size=world,
        )
        p2l[experts.layer_id] = torch.tensor(new, dtype=p2l.dtype)
        tab = experts._sm120_draft_tab
        slots_of, copies, local = _draft_tab_lists(new, world, rank, tab[0].shape[1])
        tab[0].copy_(torch.tensor(slots_of, dtype=torch.int64))
        tab[1].copy_(torch.tensor(copies, dtype=torch.int64))
        tab[2].copy_(torch.tensor(local, dtype=torch.int64))
        if rank == 0:
            report[-1] += ", %d of %d slots changed" % (sum(a != b for a, b in zip(old, new)), len(old))
    if rank == 0 and report:
        torch.cuda.synchronize()
        logger.info("SM120 MegaMoE: draft placement tick (%.2f s): %s", time.time() - start, "; ".join(report))


def _draft_slots(experts, topk_ids: torch.Tensor, ep_group) -> torch.Tensor:
    """Logical expert ids -> slots under the draft placement. A token copy goes to this GPU's own replica when it has one,
    else to the expert's replicas in turn (by token row), so that with equal token counts per GPU every replica of an expert
    gets the same share. Tensor ops only: inside a CUDA graph they are nodes of the graph."""
    tab = getattr(experts, "_sm120_draft_tab", None)
    if tab is None:
        row = _draft_row(experts).tolist()
        world, rank = ep_group.size(), ep_group.rank()
        per = len(row) // world
        auto = _DRAFT_AUTO["replicas"] > 0
        # adaptive placement: the tables are rewritten in place at a rebalance, so they are as wide as an expert can get copies
        slots_of, copies, local = _draft_tab_lists(row, world, rank, world if auto else 0)
        width = len(slots_of[0])
        dev = topk_ids.device
        tab = (
            torch.tensor(slots_of, dtype=torch.int64, device=dev),  # [E, width]
            torch.tensor(copies, dtype=torch.int64, device=dev),
            torch.tensor(local, dtype=torch.int64, device=dev),
            rank,
        )
        experts._sm120_draft_tab = tab
        if auto:
            assert world == len(row) // per and not torch.cuda.is_current_stream_capturing()
            experts._sm120_draft_cnt = torch.zeros(len(slots_of), dtype=torch.int64, device=dev)  # tokens per expert since the last tick
            _DRAFT_AUTO["layers"].append(experts)
        w13 = experts.w13_weight.data.view(torch.uint8)
        empty = sum(not bool(w13[i].any()) for i in range(w13.shape[0]))  # a slot whose weights were never loaded
        logger.info("SM120 MegaMoE: draft layer %d on its placement: %d slots, %d per GPU, up to %d replicas, %d experts "
                    "have a replica on this GPU, local slots without weights: %d",
                    experts.layer_id, len(row), per, width, int((tab[2] >= 0).sum()), empty)
    all_slots, num_reps, local_slot, rank = tab
    ids = topk_ids.to(torch.int64)
    safe = ids.clamp_min(0)  # -1 = no expert (padding): kept
    count = getattr(experts, "_sm120_draft_cnt", None)
    if count is not None:  # adaptive placement: this rank's routing, read at the next tick
        count.scatter_add_(0, safe.flatten(), (ids >= 0).flatten().to(torch.int64))
    turn = (torch.arange(ids.shape[0], device=ids.device).unsqueeze(1) + rank) % num_reps[safe]
    slots = all_slots[safe, turn]
    local = local_slot[safe]
    slots = torch.where(local >= 0, local, slots)
    return torch.where(ids >= 0, slots, ids).to(topk_ids.dtype)


# kernel formats a MoE may select: 'w4a8_rm' (the default: W4A8) and W4A4 with MXFP4 activations ('mxfp4', 'mxfp4_m')
_SELECTABLE = ("w4a8_rm", "mxfp4")


def _slot_fmt(experts) -> str:
    """The kernel format of this MoE: SGLANG_SM120_MEGA_MOE_FMT (the main model's, buffer slot 0) or
    SGLANG_SM120_MEGA_MOE_DRAFT_FMT (a draft model's)."""
    slot = _SLOTS.get((experts.num_experts, experts.top_k), 0)
    fmt = os.environ.get("SGLANG_SM120_MEGA_MOE_FMT" if slot == 0 else "SGLANG_SM120_MEGA_MOE_DRAFT_FMT", "") or _FMT
    formats = sm120_fp4().FORMATS
    allowed = [f for f, v in formats.items() if v == 32 and f.startswith(_SELECTABLE)]
    if fmt not in allowed:
        raise ValueError(f"SM120 MegaMoE: format {fmt!r} is not one of {allowed}")
    return fmt


def _build_packed_copy(experts, fmt: str) -> None:
    """A copy of this rank's expert weights in the kernel's packed layout for `fmt` (each 16-row block's lanes in MMA
    fragment order), from the row-major weights as FlashInfer holds them (W13 up rows first when it loads them that way).
    One expert at a time: the unpacked codes take twice the weights' bytes."""
    fp4 = sm120_fp4()
    w13, w2 = experts.w13_weight.data.view(torch.uint8), experts.w2_weight.data.view(torch.uint8)
    e, two_i, half_h = w13.shape
    perm = fp4._l1_rows(two_i // 2, w13.device, experts.mega_sm120_up_first)
    pack = fp4._pack_w_a8 if fmt.startswith("w4a8") else fp4._pack_w
    p13, p2 = torch.empty_like(w13), torch.empty_like(w2)
    for j in range(e):
        p13[j] = pack(fp4._unpack_e2m1(w13[j : j + 1])[:, perm]).view(two_i, half_h)
        p2[j] = pack(fp4._unpack_e2m1(w2[j : j + 1])).view(w2.shape[1:])
    if _dynamic_eplb():
        # as the scale copies: parameters whose first dimension is the local expert count move with the experts
        experts.register_parameter("mega_sm120_pw13", torch.nn.Parameter(p13, requires_grad=False))
        experts.register_parameter("mega_sm120_pw2", torch.nn.Parameter(p2, requires_grad=False))
        p13, p2 = experts.mega_sm120_pw13.data, experts.mega_sm120_pw2.data
    experts.mega_sm120_weights = (p13, p2)
    experts.mega_sm120_fmt = fmt
    key = ("fmt", experts.num_experts, fmt)
    if key not in _DYN_LOGGED:
        _DYN_LOGGED.add(key)
        logger.info(
            "SM120 MegaMoE: format %s for the %d-expert MoE: packed weight copies %s %s per layer (%.0f MB)%s",
            fmt, experts.num_experts, tuple(p13.shape), tuple(p2.shape), (p13.numel() + p2.numel()) / 2**20,
            ", registered as expert parameters (dynamic EPLB)" if _dynamic_eplb() else "",
        )


def _max_tokens_per_rank() -> int:
    return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()


def use_sm120_mega_moe(moe, hidden_states: torch.Tensor) -> bool:
    """Rank-uniform: every rank sees the same per-rank token counts (or, in CUDA graph capture, the same padded
    batch)."""
    if not sm120_mega_moe_enabled() or not getattr(moe.experts, "_mega_moe_weights_built", False):
        return False
    if getattr(moe, "num_fused_shared_experts", 0) != 0:  # the kernel routes only the routed experts
        return False
    # the shared expert runs on this rank's tokens only: it must be whole here (SGLANG_SHARED_EXPERT_TP1=1), not a TP
    # shard summed over the ranks
    if getattr(moe, "shared_experts", None) is not None and not getattr(moe, "_shared_expert_tp1", False):
        return False
    from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    if get_is_capture_mode():
        use = hidden_states.shape[0] <= _max_tokens_per_rank()
    else:
        global_num_tokens = get_dp_global_num_tokens()
        use = bool(global_num_tokens) and max(global_num_tokens) <= _max_tokens_per_rank()
    if not use and _draft_row(moe.experts) is not None:
        raise RuntimeError("SM120 MegaMoE: a draft MoE layer with a draft placement got a call above the kernel's per-rank "
                           "token limit; raise SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK or drop the placement")
    key = (use, moe.experts.num_experts)
    if key not in _LOGGED:  # once per process, path and MoE shape
        _LOGGED.add(key)
        logger.info("SM120 MegaMoE: first call on the %s path (%d experts, %d local tokens)",
                    "mega kernel" if use else "configured MoE", moe.experts.num_experts, hidden_states.shape[0])
    return use


def _ue8m0_bytes(scale: torch.Tensor) -> torch.Tensor:
    # SGLang keeps the UE8M0 block scales as e8m0 bytes, or as fp32 powers of two
    if scale.dtype == torch.float32:
        return ((scale.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)
    assert scale.element_size() == 1, scale.dtype
    return scale.view(torch.uint8)


def build_sm120_mega_moe_scales(experts, w13_up_first: bool) -> None:
    """At load, from the checkpoint's scales (before another backend rearranges them): the kernel's scale copy.
    `w13_up_first`: W13 holds the up rows first (FlashInfer CUTLASS loads it that way)."""
    if getattr(experts, "_mega_moe_weights_built", False):
        return
    _SLOTS.setdefault((experts.num_experts, experts.top_k), len(_SLOTS))
    fp4 = sm120_fp4()
    w13, w2 = experts.w13_weight.data, experts.w2_weight.data
    s13 = _ue8m0_bytes(experts.w13_weight_scale_inv.data)
    s2 = _ue8m0_bytes(experts.w2_weight_scale_inv.data)
    (_, ws13), (_, ws2) = fp4.transform_fp4_weights_for_mega_moe_sm120(
        (w13.view(torch.uint8), s13), (w2.view(torch.uint8), s2), _FMT, w13_up_first
    )
    if _dynamic_eplb():
        _install_eplb_dtype_shim()
        # Dynamic EPLB moves, for every parameter of the experts module whose first dimension is the local expert
        # count, the slice of each expert that changes place. The kernel's scale copies have that shape (one slice per expert:
        # its rows in kernel order, packed per K block), so they are registered as parameters and move with the weights.
        experts.register_parameter("mega_sm120_ws13", torch.nn.Parameter(ws13, requires_grad=False))
        experts.register_parameter("mega_sm120_ws2", torch.nn.Parameter(ws2, requires_grad=False))
        ws13, ws2 = experts.mega_sm120_ws13.data, experts.mega_sm120_ws2.data
        if "mega" not in _DYN_LOGGED:
            _DYN_LOGGED.add("mega")
            logger.info("SM120 MegaMoE: dynamic EPLB, scale copies registered as expert parameters %s %s (%s)",
                        tuple(ws13.shape), tuple(ws2.shape), ws13.dtype)
    experts.mega_sm120_scales = (ws13, ws2)
    experts.mega_sm120_up_first = w13_up_first
    experts.mega_sm120_fmt = _FMT
    experts._mega_moe_weights_built = True


def pack_sm120_mega_moe_weights(experts) -> None:
    """At load, after FlashInfer's processing (SGLANG_SM120_MEGA_MOE_PACKED=1, the main model's MoE only): the weights
    to the packed 'w4a8' layout in place (its scales are the 'w4a8_rm' + up-first ones already built), and the shared
    row-major scratch FlashInfer's calls read, allocated now, before the KV cache takes the free memory.
    With another kernel format for this MoE (SGLANG_SM120_MEGA_MOE_FMT / _DRAFT_FMT, e.g. 'mxfp4_m'): its packed copy of the
    weights instead; the row-major weights stay as they are."""
    if getattr(experts, "_mega_moe_weights_built", False) and getattr(experts, "mega_sm120_weights", None) is None:
        fmt = _slot_fmt(experts)
        if fmt != _FMT:
            _build_packed_copy(experts, fmt)
            return
    if os.environ.get("SGLANG_SM120_MEGA_MOE_PACKED", "0") != "1" or getattr(experts, "mega_sm120_packed", False):
        return
    if _SLOTS.get((experts.num_experts, experts.top_k)) != 0 or not experts.mega_sm120_up_first:
        return
    w13, w2 = experts.w13_weight.data.view(torch.uint8), experts.w2_weight.data.view(torch.uint8)
    _relayout().to_packed_(w13, w2)
    key = (tuple(w13.shape), tuple(w2.shape))
    if key not in _SCRATCH:
        _SCRATCH[key] = (torch.empty_like(w13), torch.empty_like(w2))
    experts.mega_sm120_fmt = _PACKED_FMT
    experts.mega_sm120_packed = True


def sm120_row_major_weights(experts):
    """FlashInfer's (W13, W2) for a call on this layer: the weights themselves, or for a packed layer its row-major
    weights rebuilt into the shared scratch (valid until the next packed layer's call)."""
    if not getattr(experts, "mega_sm120_packed", False):
        return experts.w13_weight, experts.w2_weight
    w13, w2 = experts.w13_weight.data, experts.w2_weight.data
    s13, s2 = _SCRATCH[(tuple(w13.view(torch.uint8).shape), tuple(w2.view(torch.uint8).shape))]
    _relayout().to_row_major(w13.view(torch.uint8), w2.view(torch.uint8), s13, s2)
    return s13.view(w13.dtype), s2.view(w2.dtype)


def _get_buffer(group, num_experts, num_max_tokens_per_rank, top_k, hidden, inter, fmt=_FMT):
    key = (id(group), num_experts, num_max_tokens_per_rank, top_k, hidden, inter, fmt)
    buf = _BUFFER.get(key)
    if buf is None:
        # the kernel's work-item table holds EL + W * TCAP * top-k / 8 tiles (kMaxTiles)
        world = group.size()
        # work-item table of the kernel (kMaxTiles): 2304 in the default build; SGLANG_SM120_MEGA_MOE_MAX_TILES for a build with a
        # larger one (6400 in the kernel's 32-rank build)
        cap = (int(os.environ.get("SGLANG_SM120_MEGA_MOE_MAX_TILES", "2304")) - num_experts // world) * 8 // (world * top_k)
        if num_max_tokens_per_rank > cap:
            raise ValueError(
                f"SM120 MegaMoE supports at most {cap} tokens per rank here "
                f"(EP{world}, {num_experts} experts, top-{top_k}); set "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to at most "
                f"{cap} (now {num_max_tokens_per_rank})."
            )
        # p2p (default) or an NCCL-window transport of sm120_fp4.TRANSPORTS (e.g. lsa_where_reachable on CX8aaS hosts)
        transport = os.environ.get("SGLANG_SM120_MEGA_MOE_TRANSPORT", "p2p")
        slot = _SLOTS[num_experts, top_k]
        logger.info("SM120 MegaMoE buffer: EP%d, %d experts / top-%d (slot %d), transport %s, format %s",
                    world, num_experts, top_k, slot, transport, fmt)
        buf = sm120_fp4().Sm120Fp4MegaMoeBuffer(
            group, fmt, num_experts, num_max_tokens_per_rank, top_k, hidden, inter, transport=transport, slot=slot
        )
        _BUFFER[key] = buf
    return buf


def run_sm120_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    ep_group,
    num_tokens: int,
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    activation_clamp: Optional[float],
    routed_scaling_factor: float,
    router: Optional[dict] = None,
) -> torch.Tensor:
    if router is not None:  # the kernel routes: topk_ids / topk_weights are its outputs
        _rkey = ("router", int(router["router_logits"].shape[-1]))
        if _rkey not in _DYN_LOGGED:  # one log line per process and model shape: the in-kernel router is in use
            _DYN_LOGGED.add(_rkey)
            logger.info(
                "SM120 MegaMoE: in-kernel router in use (%d logical experts, top-%d, EPLB replica map: %s)",
                int(router["router_logits"].shape[-1]),
                top_k,
                "yes" if router.get("logical_to_all_physical") is not None else "no",
            )
        topk_ids = hidden_states.new_empty((num_tokens, top_k), dtype=torch.int32)
        topk_weights = hidden_states.new_empty((num_tokens, top_k), dtype=torch.float32)
    draft_row = _draft_row(experts)
    if draft_row is not None:
        assert router is None, "the in-kernel router is not wired to the draft placement"
        topk_ids = _draft_slots(experts, topk_ids, ep_group)
    buf = _get_buffer(
        ep_group,
        experts.num_experts,
        _max_tokens_per_rank(),
        top_k,
        hidden_size,
        intermediate_size,
        experts.mega_sm120_fmt,
    )
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    ws13, ws2 = experts.mega_sm120_scales
    # the row-major weights ('w4a8_rm', or packed in place), or this format's packed copy
    w13, w2 = getattr(experts, "mega_sm120_weights", None) or (experts.w13_weight.data, experts.w2_weight.data)
    sm120_fp4().fp4_mega_moe_sm120(
        y[:num_tokens],
        hidden_states[:num_tokens],
        topk_ids,
        topk_weights,
        (w13, ws13),
        (w2, ws2),
        buf,
        activation_clamp=activation_clamp,
        w13_up_first=experts.mega_sm120_up_first and experts.mega_sm120_fmt == _FMT,
        **(router or {}),
    )
    if router is not None and _dynamic_eplb():
        # The kernel routed, so SGLang's router did not count this layer's load for EPLB: count it from the physical
        # expert ids the kernel wrote (the model code has already set the current layer on the recorder).
        from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

        get_global_expert_distribution_recorder().on_select_experts(topk_ids=topk_ids.to(torch.int64))
    y = y[:num_tokens]
    if routed_scaling_factor != 1.0:
        y.mul_(routed_scaling_factor)
    return y
