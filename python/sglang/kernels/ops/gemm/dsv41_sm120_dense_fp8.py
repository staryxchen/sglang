"""Tuned tiles for the DeepSeek-V4.1 Flash W8A8 block-FP8 GEMMs on SM120.

``configs/dsv41_sm120_dense_fp8_tiles.json`` holds 56 (M, N, K, block) shapes
of the dense projections at TP8. A tuned tile is used only when the native
launch would use exactly the recorded default tile, dtypes and strides, so
the kernel and its K32 arithmetic stay the same; only BLOCK_SIZE_M/N and
GROUP_SIZE_M change. For an unlisted M in [128, 32768], round M up to 128
only for the table lookup and take the nearest smaller tuned M of the same
(N, K, block). The kernel still receives the original M: its existing row
wraparound and masked stores handle the tail without padded tensors or copies.

Enable with ``SGLANG_DSV41_SM120_DENSE_FP8_TILES=1``.
"""

import bisect
import functools
import json
import os
from typing import Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsv41_sm120.forward_context import (
    current_forward_info,
)

_TABLE = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "configs",
    "dsv41_sm120_dense_fp8_tiles.json",
)
_TUNABLE = {"BLOCK_SIZE_M", "BLOCK_SIZE_N", "GROUP_SIZE_M"}
_ALIGNMENT = 128
_MAX_TEMPLATED_M = 32768

Family = Tuple[int, int, int, int]  # N, K, block_n, block_k


@functools.lru_cache(maxsize=1)
def _load_table() -> Tuple[Dict[str, dict], Dict[Family, Tuple[List[int], List[dict]]]]:
    with open(_TABLE) as f:
        entries = json.load(f)
    by_key = {}
    by_family: Dict[Family, List[Tuple[int, dict]]] = {}
    for entry in entries:
        reference, tuned = entry["reference_config"], entry["config"]
        changed = {k for k in reference if reference[k] != tuned.get(k)}
        if reference.keys() != tuned.keys() or not changed <= _TUNABLE:
            raise ValueError(f"{_TABLE}: {entry['key']} changes {sorted(changed)}")
        m, *family = map(int, entry["key"].split("_"))
        by_key[entry["key"]] = entry
        by_family.setdefault(tuple(family), []).append((m, entry))
    families = {}
    for family, rows in by_family.items():
        rows.sort(key=lambda row: row[0])
        families[family] = ([m for m, _ in rows], [entry for _, entry in rows])
    return by_key, families


def dsv41_sm120_dense_fp8_tile(
    M: int,
    N: int,
    K: int,
    block_n: int,
    block_k: int,
    launch_config: dict,
    tensors: Dict[str, torch.Tensor],
) -> Optional[dict]:
    """The tuned launch config replacing ``launch_config``, or None.

    ``tensors`` maps A, B, C, As, Bs to the kernel's operands.
    """
    info = current_forward_info()
    if info is not None and info.mode != "candidate":
        return None
    by_key, families = _load_table()
    entry = by_key.get(f"{M}_{N}_{K}_{block_n}_{block_k}")
    if entry is None and _ALIGNMENT <= M <= _MAX_TEMPLATED_M:
        lookup_m = (M + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        ms, rows = families.get((N, K, block_n, block_k), ((), ()))
        index = bisect.bisect_right(ms, lookup_m) - 1
        if index >= 0:
            entry = rows[index]
    if entry is None or launch_config != entry["reference_config"]:
        return None
    if {name: str(t.dtype) for name, t in tensors.items()} != entry["dtypes"]:
        return None
    if {name: list(t.stride()) for name, t in tensors.items()} != entry["strides"]:
        return None
    return entry["config"]
