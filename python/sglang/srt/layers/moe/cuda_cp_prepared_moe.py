"""MXFP8 CP packets with explicit routing for SM120 CUTLASS experts."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@dataclass(frozen=True)
class PacketLayout:
    hidden: int
    topk: int

    def __post_init__(self):
        if self.hidden <= 0 or self.hidden % 128 or self.topk <= 0:
            raise ValueError(
                "CP MXFP8 packets require positive top-k and 128-aligned hidden"
            )

    @property
    def scales(self):
        return self.hidden // 32

    @property
    def bytes(self):
        return self.hidden + self.scales + 8 * self.topk


def pack_packet(q, scales, ids, weights, *, out=None):
    layout = PacketLayout(q.shape[1], ids.shape[1])
    rows = q.shape[0]
    if (
        q.dtype != torch.float8_e4m3fn
        or scales.dtype != torch.uint8
        or ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or scales.shape != (rows, layout.scales)
        or weights.shape != ids.shape
        or ids.shape[0] != rows
        or any(t.device != q.device for t in (scales, ids, weights))
    ):
        raise ValueError("Invalid typed MXFP8 CP packet fields")
    if out is not None and (
        out.shape != (rows, layout.bytes)
        or out.dtype != torch.uint8
        or out.device != q.device
        or not out.is_contiguous()
    ):
        raise ValueError("Invalid MXFP8 packet output buffer")
    return (
        torch.cat(
            [
                q.contiguous().view(torch.uint8),
                scales,
                ids.contiguous().view(torch.uint8),
                weights.contiguous().view(torch.uint8),
            ],
            dim=1,
            out=out,
        ),
        layout,
    )


@triton.jit
def _swizzle_scales(
    src,
    dst,
    ROWS: tl.constexpr,
    GROUPS: tl.constexpr,
    COL_BLOCKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // (COL_BLOCKS * 4), offset % (COL_BLOCKS * 4)
    value = tl.load(src + row * GROUPS + col, (row < ROWS) & (col < GROUPS), other=0)
    target = (
        ((row // 128) * COL_BLOCKS + col // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + col % 4
    )
    tl.store(
        dst + target, value, offset < triton.cdiv(ROWS, 128) * 128 * COL_BLOCKS * 4
    )


def swizzle_scales(scales, *, out=None):
    rows, groups = scales.shape
    if scales.dtype != torch.uint8 or not scales.is_contiguous():
        raise ValueError("MXFP8 linear scales must be contiguous uint8")
    col_blocks = triton.cdiv(groups, 4)
    size = triton.cdiv(rows, 128) * 128 * col_blocks * 4
    if out is not None and (
        out.shape != (size,)
        or out.dtype != torch.uint8
        or out.device != scales.device
        or not out.is_contiguous()
    ):
        raise ValueError("Invalid MXFP8 swizzled scale output")
    output = (
        torch.empty(size, dtype=torch.uint8, device=scales.device)
        if out is None
        else out
    )
    if scales.is_cuda:
        _swizzle_scales[(triton.cdiv(size, 256),)](
            scales, output, rows, groups, col_blocks, 256
        )
    else:
        row = torch.arange(triton.cdiv(rows, 128) * 128)[:, None]
        col = torch.arange(col_blocks * 4)[None, :]
        target = (
            ((row // 128) * col_blocks + col // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + col % 4
        )
        padded = torch.zeros((row.numel(), col.numel()), dtype=torch.uint8)
        padded[:rows, :groups] = scales
        output[target.flatten()] = padded.flatten()
    return output


def unpack_packet(packet, layout, *, workspace=None):
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if (
        packet.dtype != torch.uint8
        or packet.ndim != 2
        or packet.shape[1] != layout.bytes
    ):
        raise ValueError("Invalid MXFP8 CP packet shape")

    def field(name, begin, end, dtype):
        source = packet[:, begin:end].view(dtype)
        if workspace is None:
            return source.contiguous()
        return workspace(name, source.shape, dtype).copy_(source)

    q = field("moe_fp8", 0, layout.hidden, torch.float8_e4m3fn)
    start = layout.hidden + layout.scales
    scales = field("moe_linear_scales", layout.hidden, start, torch.uint8)
    ids = field("moe_ids", start, start + 4 * layout.topk, torch.int32)
    weights = field("moe_weights", start + 4 * layout.topk, layout.bytes, torch.float32)
    swizzled = (
        None
        if workspace is None
        else workspace(
            "moe_swizzled_scales",
            (
                triton.cdiv(packet.shape[0], 128)
                * 128
                * triton.cdiv(layout.scales, 4)
                * 4,
            ),
            torch.uint8,
        )
    )
    return Mxfp8SwizzledInput(
        q, swizzle_scales(scales, out=swizzled)
    ), StandardTopKOutput(weights, ids, None)


def can_prepare(moe):
    from sglang.srt.layers.quantization.mxfp4_flashinfer_cutlass_moe import (
        Mxfp4FlashinferCutlassMoEMethod,
    )
    from sglang.srt.layers.quantization.mxfp8_input import accepts_mxfp8_swizzled_input
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    experts = getattr(moe, "experts", None)
    dispatcher = getattr(experts, "dispatcher", None)
    method = getattr(experts, "quant_method", None)
    if (
        not isinstance(method, Mxfp4FlashinferCutlassMoEMethod)
        or not getattr(method, "_use_mxfp8_act_scaling", False)
        or getattr(moe, "num_fused_shared_experts", 0)
        or getattr(moe, "_fuse_shared_experts_inside_sbo", False)
        or getattr(moe, "reduce_results", True)
        or getattr(experts, "reduce_results", False)
        or getattr(experts, "_dwdp_bound", False)
        or getattr(moe, "_enable_a2a_moe", False)
        or not get_moe_a2a_backend().is_none()
        or type(dispatcher) is not StandardDispatcher
        or any(
            getattr(getattr(dispatcher, name, None), "hook_dict", None)
            for name in (
                "_pre_dispatch_hooks",
                "_post_dispatch_hooks",
                "_pre_combine_hooks",
                "_post_combine_hooks",
            )
        )
        or get_exec().moe.enable_eplb
    ):
        return False
    shared = getattr(moe, "shared_experts", None)
    return shared is None or accepts_mxfp8_swizzled_input(shared.gate_up_proj)


def prepare_packet(moe, local, ids, *, rank, cp_size, actual_rows, workspace=None):
    from flashinfer import mxfp8_quantize
    from sglang.srt.models.deepseek_v2 import vision_topk
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if not 0 <= rank < cp_size or not 0 <= actual_rows <= local.shape[0]:
        raise ValueError("Invalid CP rank or logical row count")
    scratch = (
        local.new_zeros((local.shape[0] * cp_size, local.shape[1]))
        if workspace is None
        else workspace(
            "router_scratch", (local.shape[0] * cp_size, local.shape[1]), local.dtype
        ).zero_()
    )
    offset = rank * local.shape[0]
    scratch[offset : offset + local.shape[0]].copy_(local)
    logits = moe.gate(scratch)[offset : offset + local.shape[0]]
    count = (
        torch.tensor(actual_rows, dtype=torch.int32, device=local.device)
        if workspace is None
        else workspace("router_count", (), torch.int32).fill_(actual_rows)
    )
    if moe.gate.e_score_correction_bias_vl is not None:
        topk = vision_topk(moe, logits, ids, num_token_non_padded=count)
    else:
        kwargs = {"input_ids": ids} if getattr(moe, "is_hash", False) else {}
        topk = moe.topk(
            local,
            logits,
            num_token_non_padded=count,
            expert_location_dispatch_info=None,
            **kwargs
        )
    if TopKOutputChecker.format_is_bypassed(topk):
        topk = topk.to_standard()
    q, scales = mxfp8_quantize(
        local, is_sf_swizzled_layout=False, alignment=32, backend="cuda"
    )
    selected = topk.topk_ids.to(torch.int32)
    weights = topk.topk_weights.float()
    live = torch.arange(local.shape[0], device=local.device) < actual_rows
    selected = selected.masked_fill(~live[:, None], -1)
    weights = weights.masked_fill(~live[:, None], 0)
    return pack_packet(
        q,
        scales.view(torch.uint8).reshape(local.shape[0], -1).contiguous(),
        selected,
        weights,
        out=(
            None
            if workspace is None
            else workspace(
                "packet",
                (local.shape[0], PacketLayout(local.shape[1], selected.shape[1]).bytes),
                torch.uint8,
            )
        ),
    )


def execute_prepared(moe, prepared, topk):
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    from sglang.srt.models.deepseek_v2 import maybe_fuse_routed_scale_and_shared_add

    dispatch = StandardDispatchOutput(prepared.data, None, topk, prepared)
    routed = moe.experts.quant_method.apply(moe.experts, dispatch).hidden_states
    shared = None
    if hasattr(moe, "shared_experts"):
        shared = moe._forward_shared_experts(prepared.data, pre_quant_input=prepared)
    output = maybe_fuse_routed_scale_and_shared_add(
        moe.experts,
        routed,
        None if moe._shared_expert_tp1 else shared,
        moe.routed_scaling_factor,
    )
    if shared is not None and moe._shared_expert_tp1 and moe._adds_replicated_output():
        output += shared
    return output
