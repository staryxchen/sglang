"""Eight-rank regression: torchrun --nproc-per-node=8 this_file --model PATH.

Checks CP ordering, one projection/gather, uneven token counts and CUDA Graph.
Reports (does not hide) local/global GEMM rounding differences. This is not a
model-quality acceptance test; full-model generation/logits need separate A/B.
"""

import argparse
from contextlib import ExitStack, nullcontext
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from safetensors import safe_open


def main(args):
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=timedelta(minutes=10))
    rank, size = dist.get_rank(), dist.get_world_size()
    assert size == 8
    from sglang.srt.layers.attention import dsv4

    if args.implementation:
        name = "sglang.srt.layers.attention.dsv4.exact_padded_projection"
        spec = importlib.util.spec_from_file_location(name, args.implementation)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
        dsv4.exact_padded_projection = module
    from sglang.srt.layers.attention.dsv4 import exact_padded_projection as impl
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Compressor
    from sglang.srt.layers.cp import interleave
    from sglang.srt.layers.cp.base import init_cp_strategy
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.runtime_context import get_parallel

    class Group:
        world_size = 8
        rank_in_group = rank
        calls = 0

        def all_gather_into_tensor(self, output, value):
            self.calls += 1
            dist.all_gather_into_tensor(output, value)

    model = Path(args.model)
    wm = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]

    def weight(layer, leaf):
        name = f"layers.{layer}.attn.compressor.{leaf}.weight"
        with safe_open(str(model / wm[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name).cuda()

    records = []
    group = Group()
    original_precision = (
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    )
    with torch.inference_mode(), ExitStack() as stack:
        stack.enter_context(
            get_parallel().override(
                tp_size=8,
                tp_rank=rank,
                attn_cp_size=8,
                attn_cp_rank=rank,
                attn_tp_size=1,
                attn_tp_rank=0,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_group=group,
                enable_prefill_cp=True,
                cp_strategy="interleave",
            )
        )
        init_cp_strategy(enable_prefill_cp=True, cp_size=8, cp_strategy="interleave")
        stack.enter_context(
            patch.object(interleave, "is_allocation_symmetric", return_value=False)
        )
        stack.enter_context(
            patch.object(
                interleave,
                "use_symmetric_memory",
                side_effect=lambda *a, **kw: nullcontext(),
            )
        )
        helper = impl.LocalCPProjection()
        for layer_id, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
            comp = DeepseekV41Compressor(5120, 512, ratio, 1e-6).cuda()
            if ratio == 2:
                comp.wkv_gate.weight.data.copy_(
                    torch.cat((weight(layer_id, "wkv"), weight(layer_id, "wgate")))
                )
                assert comp.use_fused_gate
            else:
                comp.wkv.weight.data.copy_(weight(layer_id, "wkv"))
            layer = SimpleNamespace(
                layer_id=layer_id, compress_ratio=ratio, compressor=comp
            )
            for total in (9, 31, 129, 8192, 32153, 32768):
                for alignment in (0, 8):
                    logical = [total // 8 + int(r < total % 8) for r in range(8)]
                    physical = (
                        logical
                        if alignment == 0
                        else [((max(logical) + 7) // 8) * 8] * 8
                    )
                    n = physical[rank]
                    torch.manual_seed(931 + rank)
                    x = torch.randn((n, 5120), device="cuda", dtype=torch.bfloat16)
                    x[logical[rank] :].zero_()
                    metadata = interleave.InterleaveContextParallelMetadata(
                        total_seq_lens=total,
                        bs=1,
                        per_rank_actual_token=physical,
                        max_rank_len=[max(physical)] * 8,
                        per_rank_logical_token=logical,
                    )
                    batch = SimpleNamespace(
                        attn_cp_metadata=metadata,
                        forward_mode=ForwardMode.EXTEND,
                        input_ids=torch.empty(total, device="cuda", dtype=torch.int64),
                        extend_seq_lens_cpu=[total],
                    )
                    before = group.calls
                    output = helper.project(layer, x, batch, total, total)
                    assert output is not None and group.calls - before == 1
                    for value in output:
                        assert value is None or len(value) == total
                    # Independent CP reconstruction with the same local numerical
                    # projection distinguishes row-order correctness from GEMM drift.
                    if ratio == 1:
                        local = (
                            torch.mm(
                                x, comp.wkv.weight.t(), out_dtype=torch.float32
                            ).to(torch.bfloat16),
                            None,
                        )
                    else:
                        local = comp.project(x)
                    reference = tuple(
                        (
                            None
                            if v is None
                            else impl.cp_materialize_global_token_order(
                                v.contiguous(), batch, torch.cuda.current_stream()
                            )[:total]
                        )
                        for v in local
                    )
                    assert all(
                        a is None
                        and b is None
                        or a is not None
                        and b is not None
                        and torch.equal(a, b)
                        for a, b in zip(output, reference)
                    )
                    for _ in range(3):
                        before = group.calls
                        repeated = helper.project(layer, x, batch, total, total)
                        assert group.calls - before == 1
                        assert all(
                            a is None
                            and b is None
                            or a is not None
                            and b is not None
                            and torch.equal(a, b)
                            for a, b in zip(output, repeated)
                        )
                    global_x = impl.cp_materialize_global_token_order(
                        x, batch, torch.cuda.current_stream()
                    )[:total]
                    native = comp.project(global_x)
                    errors = []
                    for a, b in zip(native, output):
                        if a is None:
                            continue
                        assert torch.isfinite(a).all() and torch.isfinite(b).all()
                        d = a.float() - b.float()
                        err = torch.tensor(
                            [
                                d.abs().max(),
                                d.norm() / a.float().norm().clamp_min(1e-30),
                            ],
                            device="cuda",
                        )
                        dist.all_reduce(err, op=dist.ReduceOp.MAX)
                        errors.append(
                            dict(max_abs=float(err[0]), relative_l2=float(err[1]))
                        )
                    # Capture all ranks in the same sequence, with no Python-side
                    # shape discovery or request-time qualification collectives.
                    warm = torch.cuda.Stream()
                    warm.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(warm):
                        helper.project(layer, x, batch, total, total)
                        helper.project(layer, x, batch, total, total)
                    torch.cuda.current_stream().wait_stream(warm)
                    torch.cuda.synchronize()
                    dist.barrier()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        captured = helper.project(layer, x, batch, total, total)
                    for _ in range(3):
                        graph.replay()
                        torch.cuda.synchronize()
                        assert all(
                            a is None
                            and b is None
                            or a is not None
                            and b is not None
                            and torch.equal(a, b)
                            for a, b in zip(output, captured)
                        )
                    assert (
                        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                        == original_precision
                    )
                    records.append(
                        dict(
                            layer=layer_id,
                            ratio=ratio,
                            total=total,
                            alignment=alignment,
                            physical_rows=physical,
                            one_gather=True,
                            ordering_bitwise=True,
                            graph_bitwise=True,
                            repeat_forwards=3,
                            graph_replays=3,
                            ratio1_fp32_output=True,
                            process_precision_unchanged=True,
                            native_projection_error=errors,
                        )
                    )
                    if rank == 0:
                        print(json.dumps(records[-1]), flush=True)
                    del (
                        graph,
                        captured,
                        output,
                        reference,
                        native,
                        local,
                        global_x,
                        x,
                        batch,
                    )
            del comp
    if rank == 0:
        Path(args.output).write_text(
            json.dumps(
                dict(
                    cases=records,
                    passed=True,
                    scope="operator ordering and graph regression; global GEMM errors reported, model quality not asserted",
                ),
                indent=2,
            )
        )
        print("CP_LOCAL_REGRESSION_PASS", len(records), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--implementation")
    main(p.parse_args())
