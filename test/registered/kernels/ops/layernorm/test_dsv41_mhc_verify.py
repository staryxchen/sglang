import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")


@pytest.mark.parametrize("rows", [9, 32])
@torch.inference_mode()
def test_verify_preserves_decode_mxfp8_input(monkeypatch, rows):
    """Speculative expansion must retain the normalized, quantized decode input."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        pytest.skip("SM120 mHC target path")

    from sglang.kernels.ops.attention.dsv41_sm120.forward_context import (
        Sm120ForwardInfo,
        sm120_forward_scope,
    )
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models import deepseek_v4_mhc as mhc

    monkeypatch.setattr(mhc, "_LEGACY_MHC_COMBINE", True)
    torch.manual_seed(1104)
    norm = RMSNorm(5120, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)
    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, True)
    hc = mhc.HcSubLayer(cfg, None, None, None, norm)
    residual = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
    pre = torch.rand(rows, 4, device="cuda", dtype=torch.float32)

    # CP is configured for this model but inactive during decode and verify.
    with sm120_forward_scope(Sm120ForwardInfo(is_extend=False)):
        decoded, decoded_q = [], []
        for row in range(rows):
            quantized = []
            decoded.append(
                mhc.combine(
                    hc,
                    mhc.HcState(residual[row : row + 1], pre[row : row + 1]),
                    quantized,
                )
            )
            decoded_q.append(quantized[0].data.view(torch.uint8))
        verified_q = []
        verified = mhc.combine(hc, mhc.HcState(residual, pre), verified_q)

    torch.testing.assert_close(verified, torch.cat(decoded), rtol=0, atol=0)
    # Crossing eight rows previously entered legacy combine and dropped MXFP8.
    torch.testing.assert_close(
        verified_q[0].data.view(torch.uint8), torch.cat(decoded_q), rtol=0, atol=0
    )
