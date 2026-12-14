"""Exercise hierarchical DP row order, graph replay, and collective fallbacks.

Run with ``python test_hier_dp.py --num-gpu 4`` on CUDA GPUs with peer access.
The reductions use exact integers except for the explicitly approximate FP64
comparison; BF16 hierarchy is not required to match NCCL bit for bit.
"""

import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.environ import envs
from sglang.srt.layers import dp_attention as dpa
from sglang.srt.runtime_context import (
    get_resources,
    get_server_args,
    reset_context,
)
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=90, stage="base-b", runner_config="4-gpu-b200")


@pytest.fixture(scope="module")
def comm():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    with ExitStack() as stack:
        # Match the server's deterministic NCCL setup before communicators exist.
        channels = str(envs.SGLANG_DETERMINISTIC_NCCL_NCHANNELS.get())
        stack.enter_context(
            temp_set_env(
                NCCL_ALGO="allreduce:tree",
                NCCL_MIN_NCHANNELS=channels,
                NCCL_MAX_NCHANNELS=channels,
            )
        )
        for name, value in {
            "SGLANG_ENABLE_HIER_DP_COMM": True,
            "SGLANG_HIER_DP_GPUS_PER_SOCKET": 2,
            "SGLANG_HIER_DP_MAX_TOKENS": 8,
            "SGLANG_HIER_DP_MAX_ROW_BYTES": 256,
            "SGLANG_ENABLE_DETERMINISTIC_INFERENCE": False,
        }.items():
            stack.enter_context(getattr(envs, name).override(value))
        ps.set_custom_all_reduce(False)
        ps.init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
        )
        try:
            publish_build_topology(
                tp_size=world, attn_dp_size=world, world_rank=rank, device="cuda"
            )
            ps.initialize_model_parallel()
            dpa.initialize_dp_attention(get_server_args())
            active = get_resources().hier_dp_comm
            assert active is not None, "test topology must activate hierarchical DP"
            yield active
        finally:
            ps.destroy_model_parallel()
            assert get_resources().hier_dp_comm is None
            ps.destroy_distributed_environment()
            reset_context()


def _gather(output, input_):
    batch = SimpleNamespace(dp_padding_mode=dpa.DpPaddingMode.MAX_LEN)
    dpa._dp_gather(output, input_, batch, is_partial=False)


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_rank_order_and_strided_staging(comm, rows):
    world, rank = comm.W, comm.rank
    # Offset and row stride are deliberately not aligned to a 16-byte vector.
    input_storage = torch.full((rows, 131), -99, dtype=torch.bfloat16, device="cuda")
    input_ = input_storage[:, 1:129]
    input_.copy_((torch.arange(rows * 128, device="cuda").view(rows, 128) % 7) + rank)
    output_storage = torch.full(
        (world * rows, 131), -99, dtype=torch.bfloat16, device="cuda"
    )
    output = output_storage[:, 1:129]
    _gather(output, input_)
    expected = torch.cat([input_ - rank + peer for peer in range(world)])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert torch.all(output_storage[:, 0] == -99)
    assert torch.all(output_storage[:, 129:] == -99)
    # A scatter destination selects this rank's rows after summing all contributors.
    result_storage = torch.full_like(input_storage, -99)
    result = result_storage[:, 1:129]
    dpa.dp_reduce_scatter_tensor(result, output)
    torch.testing.assert_close(result, input_ * world, rtol=0, atol=0)
    assert torch.all(result_storage[:, 0] == -99)
    assert torch.all(result_storage[:, 129:] == -99)


def test_integer_payload_is_copied_without_conversion(comm):
    input_ = torch.arange(32, device="cuda", dtype=torch.int64).view(2, 16)
    input_ += (1 << 40) + comm.rank * 100
    output = torch.empty((comm.W * 2, 16), device="cuda", dtype=torch.int64)
    _gather(output, input_)
    expected = torch.cat([input_ + (peer - comm.rank) * 100 for peer in range(comm.W)])
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def test_graph_replay_reads_fresh_data_and_survives_eager_shape_changes(comm):
    local = torch.zeros((3, 128), device="cuda", dtype=torch.bfloat16)
    global_ = torch.empty((comm.W * 3, 128), device="cuda", dtype=torch.bfloat16)
    result = torch.empty_like(local)
    with comm.tp.graph_capture() as capture:
        _gather(global_, local)
        dpa.dp_reduce_scatter_tensor(result, global_)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture.stream):
            _gather(global_, local)
            dpa.dp_reduce_scatter_tensor(result, global_)
    for iteration in range(5):
        local.fill_(comm.rank + iteration)
        graph.replay()
        torch.testing.assert_close(result, local * comm.W, rtol=0, atol=0)
        # Reuse the same IPC epochs with a different eager message size.
        other = torch.full((1, 128), comm.rank, device="cuda", dtype=torch.bfloat16)
        gathered = torch.empty((comm.W, 128), device="cuda", dtype=torch.bfloat16)
        _gather(gathered, other)
        torch.testing.assert_close(
            gathered[:, 0],
            torch.arange(comm.W, device="cuda", dtype=torch.bfloat16),
            rtol=0,
            atol=0,
        )


def test_bf16_reduction_against_fp64_sum(comm):
    generator = torch.Generator(device="cuda").manual_seed(217 + comm.rank)
    input_ = torch.randn(
        (comm.W * 3, 128), device="cuda", dtype=torch.bfloat16, generator=generator
    )
    output = torch.empty((3, 128), device="cuda", dtype=torch.bfloat16)
    reference = torch.empty((3, 128), device="cuda", dtype=torch.float64)
    dist.reduce_scatter_tensor(reference, input_.double(), group=comm.tp.device_group)
    dpa.dp_reduce_scatter_tensor(output, input_)
    torch.testing.assert_close(output.float(), reference.float(), rtol=0.03, atol=0.04)


@pytest.mark.parametrize("rows,dtype", [(9, torch.bfloat16), (3, torch.float32)])
def test_capacity_and_dtype_fallbacks_preserve_sum(comm, rows, dtype):
    # BF16 exceeds the configured byte cap; FP32 is an unsupported reduction dtype.
    input_ = torch.full((comm.W * rows, 128), comm.rank + 1, device="cuda", dtype=dtype)
    output = torch.empty((rows, 128), device="cuda", dtype=dtype)
    dpa.dp_reduce_scatter_tensor(output, input_)
    expected = torch.full_like(output, comm.W * (comm.W + 1) // 2)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    gathered = torch.empty_like(input_)
    _gather(gathered, output)
    torch.testing.assert_close(gathered, expected.repeat(comm.W, 1), rtol=0, atol=0)


def test_deterministic_reduction_retains_destination_invariance(comm):
    # The source kernel reduces the receiving rank first. FP32 addition order
    # matters for these exactly representable BF16 contributors.
    contributors = [float(1 << 24), 1.0, -float(1 << 24), 0.0]
    input_ = torch.full(
        (comm.W, 128), contributors[comm.rank % 4], device="cuda", dtype=torch.bfloat16
    )
    output = torch.empty((1, 128), device="cuda", dtype=torch.bfloat16)
    with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
        dpa.dp_reduce_scatter_tensor(output, input_)
    gathered = torch.empty_like(input_)
    dist.all_gather_into_tensor(gathered, output, group=comm.tp.device_group)
    torch.testing.assert_close(
        gathered, gathered[:1].expand_as(gathered), rtol=0, atol=0
    )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
