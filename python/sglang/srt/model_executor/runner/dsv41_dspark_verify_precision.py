"""Keep target decode and DSpark reductions consistent with one-token decode.

The V4.1 attention output and low-ratio KV projections contain BF16 matrix
multiplications. cuBLAS may select different reductions for one decode row and
several verification rows. Small changes there feed later quantization and
routing. This scope gives each decode or verification row the single-row reduction while
leaving the target's attention, KV pooling, MoE and acceptance logic batched.
"""

from contextlib import nullcontext
from contextvars import ContextVar

import torch
from torch.utils._python_dispatch import TorchDispatchMode


_target_precision_active = ContextVar("dsv41_target_precision_active", default=False)


def is_dsv41_target_precision_active() -> bool:
    """Whether this forward uses the target's one-token reduction path."""
    return _target_precision_active.get()


class DSparkVerifyMatmulMode(TorchDispatchMode):
    """A thread-local dispatch scope; no process-wide operator replacement."""

    def __init__(self, max_rows: int = 384):
        super().__init__()
        self.max_rows = max_rows
        self._scope_tokens = []

    def __enter__(self):
        result = super().__enter__()
        self._scope_tokens.append(_target_precision_active.set(True))
        return result

    def __exit__(self, *exc):
        try:
            return super().__exit__(*exc)
        finally:
            _target_precision_active.reset(self._scope_tokens.pop())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if not args or not isinstance(args[0], torch.Tensor):
            return func(*args, **kwargs)
        first = args[0]
        if first.device.type != "cuda" or first.dtype not in (
            torch.float32,
            torch.bfloat16,
            torch.float16,
        ):
            return func(*args, **kwargs)

        if func in (torch.ops.aten.mm.default, torch.ops.aten.mm.dtype):
            if first.ndim == 2 and 1 < first.shape[0] <= self.max_rows:
                return torch.cat(
                    [func(first[i : i + 1], *args[1:], **kwargs) for i in range(first.shape[0])],
                    dim=0,
                )
        elif func is torch.ops.aten.addmm.default and len(args) >= 3:
            bias, matrix, weight = args[:3]
            if matrix.ndim == 2 and 1 < matrix.shape[0] <= self.max_rows:
                return torch.cat(
                    [
                        func(
                            bias[i : i + 1]
                            if bias.ndim == 2 and bias.shape[0] == matrix.shape[0]
                            else bias,
                            matrix[i : i + 1],
                            weight,
                            *args[3:],
                            **kwargs,
                        )
                        for i in range(matrix.shape[0])
                    ],
                    dim=0,
                )
        elif func is torch.ops.aten.bmm.default:
            if first.ndim == 3 and 1 < first.shape[1] <= self.max_rows:
                return torch.cat(
                    [func(first[:, i : i + 1], *args[1:], **kwargs) for i in range(first.shape[1])],
                    dim=1,
                )
        return func(*args, **kwargs)


def dsv41_target_matmul_context(model_runner, forward_batch):
    """Select the SM120 PP1/TP8/CP8/EP8 eager target decode/verifier."""
    if model_runner.is_draft_worker:
        return nullcontext()
    mode = forward_batch.forward_mode
    algorithm = model_runner.spec_algorithm
    if mode.is_target_verify():
        if algorithm is None or not algorithm.is_dspark():
            return nullcontext()
    elif mode.is_decode():
        if algorithm is not None and not (algorithm.is_none() or algorithm.is_dspark()):
            return nullcontext()
    else:
        return nullcontext()
    config = model_runner.model_config.hf_text_config
    if getattr(config, "model_type", None) != "deepseek_v41":
        return nullcontext()
    if forward_batch.input_ids.device.type != "cuda":
        return nullcontext()
    from sglang.srt.runtime_context import get_parallel, get_platform

    parallel = get_parallel()
    if not get_platform().is_sm120 or (
        parallel.pp_size,
        parallel.tp_size,
        parallel.attn_cp_size,
        parallel.moe_ep_size,
    ) != (1, 8, 8, 8):
        return nullcontext()
    return DSparkVerifyMatmulMode()
