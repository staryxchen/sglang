"""``device_scalars_int64``: allocator scalars that do not stall the host.

The allocator kernels want their lengths and ``last_loc`` on the device, and
the obvious ``torch.tensor([v], device="cuda")`` pays a full stream
synchronise for each one. On the FlexKV restore path that happens on the
scheduler thread under a live forward, where it dominated the handoff. These
tests pin the two properties the replacement has to keep: the values the
kernels read, and the pointer alignment Triton specialises on.
"""

import time

import pytest
import torch

from sglang.srt.mem_cache.allocator.base import device_scalars_int64


def test_values_and_shapes_match_the_plain_construction():
    staged = device_scalars_int64((0, 7, -1), "cpu")
    assert len(staged) == 3
    for tensor, expected in zip(staged, (0, 7, -1)):
        assert tensor.shape == (1,)
        assert tensor.dtype == torch.int64
        assert tensor.device.type == "cpu"
        assert tensor.item() == expected


def test_no_values_is_an_empty_result():
    assert device_scalars_int64((), "cpu") == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_every_view_keeps_triton_pointer_alignment():
    # A fresh allocation is 512-byte aligned, and Triton compiles a separate
    # specialisation for arguments that are not divisible by 16. Staging the
    # scalars in one buffer must not quietly hand it unaligned pointers.
    staged = device_scalars_int64((11, 22, 33, 44), "cuda")
    assert [tensor.item() for tensor in staged] == [11, 22, 33, 44]
    for tensor in staged:
        assert tensor.data_ptr() % 16 == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_staging_does_not_wait_for_queued_device_work():
    # The regression this guards: the construction used to end in
    # cudaStreamSynchronize, so it waited out everything already queued on the
    # scheduler's stream instead of just moving 8 bytes.
    busy = torch.cuda.Stream()
    stream = torch.cuda.Stream()
    operand = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    device_scalars_int64((1,), "cuda")  # warm the pinned cache and the copy path

    def elapsed_ms(build):
        with torch.cuda.stream(busy):
            for _ in range(200):
                torch.mm(operand, operand)
        with torch.cuda.stream(stream):
            stream.wait_stream(busy)
            start = time.perf_counter_ns()
            build()
            taken = (time.perf_counter_ns() - start) / 1e6
        torch.cuda.synchronize()
        return taken

    blocking = min(
        elapsed_ms(lambda: torch.tensor([3], dtype=torch.int64, device="cuda"))
        for _ in range(3)
    )
    staged = min(elapsed_ms(lambda: device_scalars_int64((3,), "cuda")) for _ in range(3))
    # The queued work is tens of milliseconds; asserting an order of magnitude
    # keeps this meaningful without depending on the device's speed.
    assert staged * 5 < blocking, (staged, blocking)
