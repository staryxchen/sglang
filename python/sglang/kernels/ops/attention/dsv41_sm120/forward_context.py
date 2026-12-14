"""Per-forward facts for DeepSeek-V4.1 SM120 attention and mHC routing.

``DeepseekV4Model.forward`` publishes the forward mode and actual CP activation;
multi-row DSpark verification is not CP prefill.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Iterator, Optional


@dataclass(frozen=True)
class Sm120ForwardInfo:
    is_extend: bool
    is_cp_prefill: bool = False
    # Fixed production policy, not benchmark phase inputs.
    mode: str = field(default="candidate", init=False)
    epoch: str = field(default="multimodal_validation", init=False)
    capture_isl: Optional[int] = field(default=None, init=False)


_current: Optional[Sm120ForwardInfo] = None


def current_forward_info() -> Optional[Sm120ForwardInfo]:
    return _current


@contextlib.contextmanager
def sm120_forward_scope(info: Sm120ForwardInfo) -> Iterator[None]:
    global _current
    previous, _current = _current, info
    try:
        yield
    finally:
        _current = previous


def is_extend_forward() -> bool:
    return _current is not None and _current.is_extend


def is_cp_prefill_forward() -> bool:
    return _current is not None and _current.is_cp_prefill
