"""Opt-in dispatch for the validated DeepSeek V4.1 G8 BF16 WoA contraction."""

from __future__ import annotations

import functools
import logging
import os

import torch


logger = logging.getLogger(__name__)
_IMPL = os.environ.get("SGLANG_DSV41_WOA_IMPL", "baseline")
if _IMPL not in ("baseline", "sm120"):
    raise ValueError(
        "SGLANG_DSV41_WOA_IMPL must be 'baseline' or 'sm120', got " + repr(_IMPL)
    )
_SEEN_ROUTES: set[tuple] = set()


@functools.lru_cache(maxsize=None)
def _is_sm120(device: torch.device) -> bool:
    return torch.version.hip is None and torch.cuda.get_device_capability(device) == (12, 0)


def _config_parameters(m: int) -> tuple[int, int, int, int, int, int, bool]:
    """Frozen no-split selection, measured and validated for M1..96."""
    if not 1 <= m <= 96:
        raise ValueError("WoA SM120 selection requires 1 <= M <= 96")
    if m <= 16:
        return (16, 32, 128, 1, 4, 3, False)
    if m <= 32:
        return (32, 32, 128, 1, 4, 3, False)
    if m <= 64:
        return (64, 32, 64, 1, 4, 3, False)
    return (64, 64, 64, 1, 4, 3, False)


@functools.lru_cache(maxsize=4)
def _kernel_config(parameters: tuple):
    # Baseline and all unsupported inputs never import/compile this kernel.
    from sglang.kernels.ops.gemm.dsv41_woa_sm120_kernel import WoaConfig

    return WoaConfig(*parameters)


def _log_route_once(x: torch.Tensor, phase: str, actual: str, kernel_source: str) -> None:
    key = (os.getpid(), phase, tuple(x.shape), actual)
    if key in _SEEN_ROUTES:
        return
    _SEEN_ROUTES.add(key)
    logger.info(
        "DSV41_WOA_ROUTE pid=%d phase=%s requested=%s actual=%s "
        "shape=%s stride=%s device=%s config=%s dispatcher=%s kernel=%s",
        key[0], phase, _IMPL, actual, tuple(x.shape), tuple(x.stride()),
        x.device, _config_parameters(x.shape[0]) if actual == "sm120" else None,
        __file__, kernel_source,
    )


def try_wo_a_bf16_sm120(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    is_decode: bool,
    is_target_verify: bool,
    is_prefill: bool,
    fast_path: bool,
    fp8_grid: bool,
    emit_fp8: bool,
) -> torch.Tensor | None:
    """Return BF16 token-major result, or None to preserve the original helper.

    Both target verification and DSPARK draft call the shared model helper.
    DSPARK uses TARGET_VERIFY forward mode, so its rows pass the same gate.
    No exception is caught: an eligible enabled kernel failure must be visible.
    """
    if (
        not fast_path
        or is_prefill
        or not (is_decode or is_target_verify)
        or fp8_grid
        or emit_fp8
        or x.ndim != 3
        or x.shape[1:] != (8, 4096)
        or not 1 <= x.shape[0] <= 96
        or weight.shape != (8, 1024, 4096)
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != weight.device
        or x.stride(2) != 1
        or x.stride(1) != 4096
        or x.stride(0) < 32768
        or not weight.is_contiguous()
        or not _is_sm120(x.device)
    ):
        return None
    phase = "verify" if is_target_verify else "decode"
    if _IMPL == "baseline":
        _log_route_once(x, phase, "baseline", "original_model_helper")
        return None

    from sglang.kernels.ops.gemm import dsv41_woa_sm120_kernel as kernel

    output = kernel.wo_a_bf16_sm120(
        x, weight, config=_kernel_config(_config_parameters(x.shape[0]))
    )
    _log_route_once(x, phase, "sm120", kernel.__file__)
    return output
