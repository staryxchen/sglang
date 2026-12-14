"""Numerical regressions for the bounded DSpark target precision scope."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.runner.dsv41_dspark_verify_precision import (
    DSparkVerifyMatmulMode,
    is_dsv41_target_precision_active,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="NVIDIA CUDA required",
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 2, 17, 384])
@pytest.mark.parametrize("operation", ["mm", "mm_dtype", "bmm"])
@torch.inference_mode()
def test_single_row_reductions(dtype, rows, operation):
    if operation == "mm_dtype" and dtype == torch.float32:
        pytest.skip("CUDA mm out_dtype supports BF16/FP16 inputs")
    torch.manual_seed(1104)
    x = torch.randn(rows, 4096, device="cuda", dtype=dtype)
    weight = torch.randn(128, 4096, device="cuda", dtype=dtype).t()
    if operation == "bmm":
        x = torch.stack((x, x * 0.75))
        weight = torch.stack((weight, weight * 0.5))
        expected = torch.cat(
            [torch.bmm(x[:, i : i + 1], weight) for i in range(rows)], dim=1
        )
        with DSparkVerifyMatmulMode():
            actual = torch.bmm(x, weight)
    else:
        kwargs = {"out_dtype": torch.float32} if operation == "mm_dtype" else {}
        expected = torch.cat(
            [torch.mm(x[i : i + 1], weight, **kwargs) for i in range(rows)]
        )
        with DSparkVerifyMatmulMode():
            actual = torch.mm(x, weight, **kwargs)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("bias_shape", [(), (128,), (1, 128), (17, 128)])
@torch.inference_mode()
def test_addmm_preserves_bias_broadcast_and_scalars(dtype, bias_shape):
    torch.manual_seed(1104)
    x = torch.randn(17, 4096, device="cuda", dtype=dtype)
    weight = torch.randn(128, 4096, device="cuda", dtype=dtype).t()
    bias = torch.randn(bias_shape, device="cuda", dtype=dtype)
    expected = torch.cat(
        [
            torch.addmm(
                bias[i : i + 1] if bias_shape == (17, 128) else bias,
                x[i : i + 1],
                weight,
                alpha=0.75,
                beta=0.25,
            )
            for i in range(17)
        ]
    )
    with DSparkVerifyMatmulMode():
        actual = torch.addmm(bias, x, weight, alpha=0.75, beta=0.25)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,dtype",
    [(0, torch.bfloat16), (385, torch.bfloat16), (17, torch.float64)],
)
@pytest.mark.parametrize("operation", ["mm", "addmm", "bmm"])
@torch.inference_mode()
def test_unsupported_shapes_and_dtypes_pass_through(rows, dtype, operation):
    torch.manual_seed(1104)
    x = torch.randn(rows, 512, device="cuda", dtype=dtype)
    weight = torch.randn(512, 64, device="cuda", dtype=dtype)
    bias = torch.randn(64, device="cuda", dtype=dtype)
    if operation == "mm":
        compute = lambda: torch.mm(x, weight)
    elif operation == "addmm":
        compute = lambda: torch.addmm(bias, x, weight)
    else:
        compute = lambda: torch.bmm(x.unsqueeze(0), weight.unsqueeze(0))
    expected = compute()
    with DSparkVerifyMatmulMode():
        actual = compute()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def test_out_overload_retains_native_output_buffer():
    torch.manual_seed(1104)
    x = torch.randn(17, 4096, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16)
    expected = torch.mm(x, weight)
    output = torch.empty_like(expected)
    with DSparkVerifyMatmulMode():
        actual = torch.mm(x, weight, out=output)
    assert actual is output
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("rows", [15, 16, 17, 33, 384])
@torch.inference_mode()
def test_router_threshold_preserves_single_token_logits(rows):
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("TinyGEMM requires SM90+")
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.srt.models.deepseek_v2 import MoEGate

    torch.manual_seed(1104)
    config = SimpleNamespace(
        n_routed_experts=384,
        hidden_size=7168,
        topk_method="noaux_tc",
        router_fp32=False,
    )
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            gate = MoEGate(config, quant_config=None, is_deepseek_v4=True)
    finally:
        torch.set_default_dtype(old_dtype)
    gate.weight.copy_(torch.randn_like(gate.weight))
    x = torch.randn(rows, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    assert gate.tiny_router_gemm_max_tokens == 16
    with get_context().override_server_args(enable_deterministic_inference=False):
        expected = torch.cat([gate(x[i : i + 1]) for i in range(rows)])
        with DSparkVerifyMatmulMode():
            actual = gate(x)
        assert not is_dsv41_target_precision_active()
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert actual.dtype == torch.float32
        if rows > gate.tiny_router_gemm_max_tokens:
            # Outside target precision (including prefill), retain native GEMM.
            prefill = gate(x)
            torch.testing.assert_close(
                prefill, linear_bf16_fp32(x, gate.weight), atol=0, rtol=0
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
