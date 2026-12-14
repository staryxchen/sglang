"""Dispatch guards and SM120 bitwise regression tests for ragged dense FP8."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.gemm import dsv41_sm120_dense_fp8 as tiles


def operands(entry):
    return {
        name: SimpleNamespace(
            dtype=getattr(torch, dtype.removeprefix("torch.")),
            stride=lambda name=name: tuple(entry["strides"][name]),
        )
        for name, dtype in entry["dtypes"].items()
    }


def select(m, entry, tensors=None, config=None, family=None):
    _, n, k, bn, bk = map(int, entry["key"].split("_"))
    with mock.patch.object(tiles, "current_forward_info", return_value=None):
        return tiles.dsv41_sm120_dense_fp8_tile(
            m, *(family or (n, k, bn, bk)),
            entry["reference_config"] if config is None else config,
            operands(entry) if tensors is None else tensors,
        )


def test_exact_entries_unchanged():
    by_key, _ = tiles._load_table()
    for key, entry in by_key.items():
        assert select(int(key.split("_")[0]), entry) == entry["config"]


@pytest.mark.parametrize("m", [3841, 3936, 3968, 4000, 4024, 4056, 4072, 4095, 4096])
def test_ragged_uses_logical_aligned_lookup(m):
    by_key, _ = tiles._load_table()
    anchor = 4096 if m > 3968 else 2048
    entry = by_key[f"{anchor}_1152_5120_32_32"]
    assert select(m, entry) == entry["config"]


@pytest.mark.parametrize("m", [-1, 0, 1, 16, 64, 127, 128, 1024, 1920, 32769])
def test_unknown_or_out_of_range_shape_falls_back(m):
    entry = tiles._load_table()[0]["2048_1152_5120_32_32"]
    assert select(m, entry) is None


def test_lower_and_upper_ragged_boundaries():
    by_key, _ = tiles._load_table()
    assert select(2047, by_key["2048_1152_5120_32_32"]) == by_key["2048_1152_5120_32_32"]["config"]
    assert select(32767, by_key["8192_1152_5120_32_32"]) == by_key["8192_1152_5120_32_32"]["config"]


def test_reference_dtype_stride_family_guards():
    entry = tiles._load_table()[0]["4096_1152_5120_32_32"]
    assert select(4000, entry, config={**entry["reference_config"], "BLOCK_SIZE_K": 64}) is None
    assert select(4000, entry, family=(1153, 5120, 32, 32)) is None
    assert select(4000, entry, family=(1152, 5120, 128, 128)) is None
    for name in ("A", "B", "C", "As", "Bs"):
        args = operands(entry)
        args[name] = SimpleNamespace(dtype=torch.float16, stride=args[name].stride)
        assert select(4000, entry, tensors=args) is None
        args = operands(entry)
        args[name] = SimpleNamespace(dtype=args[name].dtype, stride=lambda: (1, 999))
        assert select(4000, entry, tensors=args) is None


def test_reference_forward_context_falls_back():
    entry = tiles._load_table()[0]["4096_1152_5120_32_32"]
    with mock.patch.object(tiles, "current_forward_info", return_value=SimpleNamespace(mode="reference")):
        assert tiles.dsv41_sm120_dense_fp8_tile(
            4000, 1152, 5120, 32, 32, entry["reference_config"], operands(entry)
        ) is None


SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(not SM120, reason="requires SM120")
@pytest.mark.parametrize("m", [511, 513, 1023, 2047, 2049, 4000, 4024, 4072, 4095, 4097, 8191, 32767])
def test_public_dispatch_bitwise_and_graph(m):
    from sglang.kernels.ops.gemm import fp8_kernel as fp8

    torch.manual_seed(503+m)
    n, k = 4096, 1280
    a = (torch.randn((m, k), device="cuda", dtype=torch.bfloat16)*24).to(torch.float8_e4m3fn)
    b = (torch.randn((n, k), device="cuda", dtype=torch.bfloat16)*24).to(torch.float8_e4m3fn)
    asc = torch.pow(2.0, torch.randint(-12, -4, (m, k//32), device="cuda").float())
    bsc = torch.pow(2.0, torch.randint(-12, -4, (n//32, k//32), device="cuda").float())

    def run():
        return fp8.w8a8_block_fp8_matmul_triton(a, b, asc, bsc, [32, 32], torch.bfloat16)

    with mock.patch.object(fp8, "_DSV41_SM120_DENSE_FP8_TILES", False):
        expected = run()
    with mock.patch.object(fp8, "_DSV41_SM120_DENSE_FP8_TILES", True):
        actual = run()
        assert actual.shape == (m, n)
        assert actual.is_contiguous()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.isfinite(actual).all().item()
        if m == 4024:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured.view(torch.int16), expected.view(torch.int16))
