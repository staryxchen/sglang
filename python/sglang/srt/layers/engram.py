"""Engram: gated n-gram hash memory added to the hc residual stream.

The token map, hash multipliers and prime layout must match
sglang.kernels.ops.embeddings.engram_hash to produce identical hash ids.
"""

from __future__ import annotations

import ctypes
import errno
import functools
import glob
import logging
import mmap
import os
import re
import time
from typing import Optional

import msgspec
import numpy as np
import torch
from torch import nn

from sglang.kernels.ops.attention.dsv4.torch_quant import FP8_BLOCK_SIZE
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate
from sglang.kernels.ops.embeddings.engram_gather import engram_gather
from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_DECODE,
    MODE_EXTEND,
    MODE_VERIFY,
    engram_commit_history,
    engram_hash_extend_and_commit,
    engram_hash_ids,
    engram_hash_ids_and_commit,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.cuda_wrapper import (
    find_loaded_library,
)
from sglang.srt.distributed.parallel_state import inplace_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    attn_cp_all_gather_into_tensor,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_global_dp_buffer_len,
    is_dp_gatherv_active,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.managers.schedule_batch import MM_PAD_SHIFT_VALUE
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_model, get_parallel, get_serving
from sglang.srt.utils import add_prefix, is_cuda, is_gfx95_supported, is_hip
from sglang.srt.utils.hf_transformers.tokenizer import get_tokenizer

logger = logging.getLogger(__name__)


_MILLER_RABIN_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

_is_hip = is_hip()


def _cuda_kernels(t: torch.Tensor) -> bool:
    """True where the Triton kernels apply (CUDA and gfx950); other ROCm GPUs and CPU
    take the torch paths."""
    return t.is_cuda and (is_cuda() or is_gfx95_supported())


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin; exact for n < 3.3e24 with these witnesses."""
    if n < 2:
        return False
    for p in _MILLER_RABIN_WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in _MILLER_RABIN_WITNESSES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Token id -> compressed id, plus the compressed vocab size. The size feeds every
    hash multiplier, so a mismatch rehashes the whole table."""
    from tokenizers import Regex, normalizers

    # A private-use sentinel keeps a lone-space token from collapsing to "" under Strip().
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token has nothing to normalize; key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, vocab_size: int
) -> torch.Tensor:
    """One odd multiplier per (layer, lookback) from a per-layer RNG, bounded so that
    token_id * multiplier fits in int64."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


class EngramLayout(msgspec.Struct, frozen=True):
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][n-gram size][head]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config) -> Optional[EngramLayout]:
        """Primes are drawn in (layer, n-gram size, head) order from one shared
        ascending sequence starting above engram_vocab_size - 1."""
        layer_ids = tuple(config.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = config.engram_max_ngram_size, config.engram_n_heads
        vocab_size = config.engram_vocab_size
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], vocab_size - 1
                for _ in range(n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(config.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=config.engram_head_dim,
        )


def compute_engram_hash_ids(
    tokens: torch.Tensor,
    blocked: torch.Tensor,
    pad_id: int,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """tokens [T, n]: column 0 is the token itself, column s its s-th predecessor;
    blocked [T, n] marks look-back that ran off the sequence start. Returns
    [T, n_engram_layers, (n - 1) * n_heads] row ids into each layer's table."""
    compressed = torch.where(blocked, pad_id, token_map[tokens])
    products = compressed.unsqueeze(1) * multipliers
    # After step i the running xor is the (i + 1)-gram hash, bucketed by that
    # n-gram size's primes.
    rolling, hashes = products[..., 0], []
    for i in range(1, tokens.shape[-1]):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1])
    return torch.cat(hashes, dim=-1) + offsets


class EngramHasher(nn.Module):
    """Hash ids for every token of a forward batch, [T, n_engram_layers, n_hash_cols]."""

    def __init__(
        self,
        layout: EngramLayout,
        tokenizer,
        pad_id: int,
        compressed_vocab_size: int,
    ):
        super().__init__()
        self.max_ngram_size = layout.max_ngram_size
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        assert vocab_size == compressed_vocab_size, (
            f"the tokenizer normalizes to {vocab_size} distinct tokens but the config "
            f"expects {compressed_vocab_size}; every hash multiplier depends on it"
        )
        self.pad_id = token_map[pad_id]
        flat = [
            [p for per_ngram in layer for p in per_ngram] for layer in layout.primes
        ]
        offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat])
        multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        self.register_buffer("token_map", torch.tensor(token_map), persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.image_token_id: Optional[int] = None
        self.history: Optional[torch.Tensor] = None
        self.pad_row = 0
        # typing only
        self.token_map: torch.Tensor
        self.multipliers: torch.Tensor
        self.primes: torch.Tensor
        self.offsets: torch.Tensor

    def init_history(self, num_req_slots: int, device) -> None:
        """Allocate oldest-first history with a spare row for graph padding."""
        self.history = torch.zeros(
            num_req_slots + 1,
            self.max_ngram_size - 1,
            dtype=torch.int32,
            device=device,
        )
        self.pad_row = num_req_slots

    @classmethod
    def from_config(
        cls, config, layout: EngramLayout, *, image_token_id: Optional[int] = None
    ) -> EngramHasher:
        # The compressed token map is built with the HF normalizers, so the HF
        # tokenizer backend is used here whatever the serving backend is.
        tokenizer = get_tokenizer(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            tokenizer_backend="huggingface",
        )
        result = cls(
            layout,
            tokenizer,
            config.engram_pad_token_id,
            config.engram_compressed_vocab_size,
        )
        result.image_token_id = image_token_id
        return result

    def forward(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        assert self.history is not None, "EngramHasher.init_history was not called"
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        if num_tokens == 0:
            return torch.empty(
                (0, self.primes.shape[0], self.offsets.shape[1]),
                dtype=torch.int64,
                device=input_ids.device,
            )
        mode = forward_batch.forward_mode
        if mode.is_idle():
            # Idle DP-attention rows are padding but still join lookup collectives.
            # Do not hash them or update request history.
            return torch.zeros(
                (num_tokens, self.primes.shape[0], self.offsets.shape[1]),
                dtype=torch.int64,
                device=input_ids.device,
            )
        if (
            mode.is_extend()
            and not mode.is_target_verify()
            and envs.SGLANG_OPT_ENGRAM_EXTEND_HASH.get()
            and _cuda_kernels(input_ids)
            and forward_batch.extend_seq_lens_cpu is not None
        ):
            history = forward_batch.engram_history
            return engram_hash_extend_and_commit(
                input_ids,
                forward_batch.positions,
                history=self.history if history is None else history,
                commit_history=self.history,
                req_slots=forward_batch.req_pool_indices,
                starts=forward_batch.extend_start_loc,
                lengths=forward_batch.extend_seq_lens,
                num_real=sum(forward_batch.extend_seq_lens_cpu),
                history_via_slots=history is None,
                out_cache_loc=forward_batch.out_cache_loc,
                token_map=self.token_map,
                multipliers=self.multipliers,
                primes=self.primes,
                offsets=self.offsets,
                pad_id=self.pad_id,
                image_token_id=self.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
        req_slots = forward_batch.req_pool_indices
        bs = req_slots.shape[0]
        device = input_ids.device
        # Tokens at or past num_real are graph padding. History comes from
        # self.history via req_slots unless the scheduler supplied this extend's rows.
        num_real, block, row, starts = num_tokens, 1, None, None
        history, hist_via_slots = self.history, True
        if mode.is_decode():
            kmode = MODE_DECODE
            commit_rows, commit_last = req_slots, None
        elif mode.is_target_verify():
            block = int(forward_batch.spec_info.draft_token_num)
            assert num_tokens == bs * block, (
                "engram target-verify expects one equal block per request, got "
                f"{num_tokens} tokens for {bs} requests of {block}"
            )
            kmode = MODE_VERIFY
            commit_rows = commit_last = None
        else:
            assert mode.is_extend(), (
                f"engram serves extend, target-verify and decode, not {mode}"
            )
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            starts = forward_batch.extend_start_loc.to(torch.int64)
            lens_cpu = forward_batch.extend_seq_lens_cpu
            row = torch.repeat_interleave(
                torch.arange(bs, device=device),
                lens,
                # The host total skips the device sum's sync.
                output_size=sum(lens_cpu) if lens_cpu is not None else None,
            )
            num_real = row.shape[0]
            kmode = MODE_EXTEND
            if forward_batch.engram_history is not None:
                history, hist_via_slots = forward_batch.engram_history, False
            commit_rows = torch.where(lens > 0, req_slots, self.pad_row)
            commit_last = (starts + lens - 1).clamp(0, num_tokens - 1)

        if _cuda_kernels(input_ids):
            if kmode == MODE_DECODE:
                # out_cache_loc 0 marks the CUDA-graph padded rows that must not commit.
                assert forward_batch.out_cache_loc is not None
                return engram_hash_ids_and_commit(
                    input_ids,
                    forward_batch.positions,
                    history=self.history,
                    req_slots=req_slots,
                    out_cache_loc=forward_batch.out_cache_loc,
                    token_map=self.token_map,
                    multipliers=self.multipliers,
                    primes=self.primes,
                    offsets=self.offsets,
                    pad_id=self.pad_id,
                    image_token_id=self.image_token_id,
                    mm_pad_shift=MM_PAD_SHIFT_VALUE,
                )
            hash_ids, tokens = engram_hash_ids(
                input_ids,
                forward_batch.positions,
                mode=kmode,
                history=history,
                token_map=self.token_map,
                multipliers=self.multipliers,
                primes=self.primes,
                offsets=self.offsets,
                pad_id=self.pad_id,
                num_real=num_real,
                req_slots=req_slots if hist_via_slots else None,
                block=block,
                row=row,
                starts=starts,
                image_token_id=self.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
        else:
            hash_ids, tokens = self._torch_hash_ids(
                input_ids,
                forward_batch.positions,
                kmode,
                history[req_slots] if hist_via_slots else history,
                num_real,
                block,
                row,
                starts,
            )
        if commit_rows is not None:
            # Padded rows must not overwrite a live request's history.
            last_tokens = tokens if commit_last is None else tokens[commit_last]
            out_loc = forward_batch.out_cache_loc
            if out_loc is not None:
                if commit_last is not None:
                    out_loc = out_loc[commit_last]
                commit_rows = torch.where(out_loc == 0, self.pad_row, commit_rows)
            self.history[commit_rows] = (
                last_tokens[:, : n - 1].flip(-1).to(self.history.dtype)
            )
        return hash_ids

    def _torch_hash_ids(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kmode: int,
        history: torch.Tensor,
        num_real: int,
        block: int,
        row: Optional[torch.Tensor],
        starts: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Non-CUDA fallback of the hash kernel: predecessor table [T, n] and hash ids.
        ``history`` is already the per-request [bs, n - 1] rows of this batch."""
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        device = input_ids.device
        input_ids = input_ids.to(torch.int64)
        shifts = torch.arange(n, device=device)
        if kmode == MODE_DECODE:
            tokens = torch.cat(
                [input_ids.unsqueeze(-1), history.to(torch.int64).flip(-1)], dim=-1
            )
        else:
            t = torch.arange(num_real, device=device)
            if kmode == MODE_VERIFY:
                row = t // block
                offset = t - row * block
            else:
                offset = t - starts[row]
            # Predecessor at shift s of token t: an earlier token of the same run
            # when s <= offset, else history[row, -(s - offset)].
            from_batch = shifts.unsqueeze(0) <= offset.unsqueeze(-1)
            in_batch = input_ids[(t.unsqueeze(-1) - shifts).clamp_min(0)]
            hist_col = (n - 2 - (shifts.unsqueeze(0) - offset.unsqueeze(-1) - 1)).clamp(
                0, n - 2
            )
            from_hist = history.to(torch.int64)[row].gather(1, hist_col)
            tokens = torch.where(from_batch, in_batch, from_hist)
        if num_real < num_tokens:
            tokens = torch.cat([tokens, tokens.new_zeros(num_tokens - num_real, n)])
        positions = positions.to(torch.int64)
        blocked = positions.unsqueeze(-1) < shifts
        if num_real < num_tokens:
            blocked[num_real:] = True
        if self.image_token_id is not None:
            # Scheduler-provided history still carries the multimodal pad ids.
            tokens = tokens.masked_fill(
                tokens >= MM_PAD_SHIFT_VALUE, self.image_token_id
            )
            # Once a lookback hits an image, every older predecessor is PAD.
            blocked = (
                (blocked | (tokens == self.image_token_id))
                .to(torch.int32)
                .cummax(-1)
                .values.bool()
            )
        hash_ids = compute_engram_hash_ids(
            tokens,
            blocked,
            self.pad_id,
            self.token_map,
            self.multipliers,
            self.primes,
            self.offsets,
        )
        return hash_ids, tokens

    def commit_after_verify(
        self,
        verify_ids_2d: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit anchor + accepted drafts; the bonus is the next block's anchor."""
        assert self.history is not None, "EngramHasher.init_history was not called"
        if _cuda_kernels(self.history):
            engram_commit_history(
                self.history, verify_ids_2d, req_pool_indices, commit_lens
            )
            return
        n1 = self.max_ngram_size - 1
        req = req_pool_indices.to(torch.int64)
        window = torch.cat(
            [self.history[req], verify_ids_2d.to(self.history.dtype)], dim=1
        )
        cols = commit_lens.to(torch.int64).unsqueeze(-1) + torch.arange(
            n1, device=window.device
        )
        self.history[req] = window.gather(1, cols)


_THP_DIR = "/sys/kernel/mm/transparent_hugepage"


def _thp_page_size() -> int:
    """PMD-mapped THP size, i.e. the granularity cudaHostRegister pins at."""
    try:
        with open(f"{_THP_DIR}/hpage_pmd_size") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 2 << 20


_THP_SIZE = _thp_page_size()


def _thp_mode(knob: str) -> str:
    """Active mode of a transparent_hugepage sysfs knob ("" if unreadable)."""
    try:
        with open(f"{_THP_DIR}/{knob}") as f:
            m = re.search(r"\[(\w+)\]", f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


def _huge_pages_backing(addr: int) -> tuple[int, int]:
    """(mapped_kB, huge_kB) of the VMA holding addr, from /proc/self/smaps.
    The only evidence that the kernel really handed out huge pages.

    hugetlb VMAs report nothing in Rss (the pages are not on the LRU); their
    size shows up in {Private,Shared}_Hugetlb instead, so count that into both
    totals to keep the "100% huge" accounting meaningful for either backing.
    """
    mapped = huge = hugetlb = 0
    inside = False
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
                if m:
                    if inside:
                        break
                    inside = int(m.group(1), 16) <= addr < int(m.group(2), 16)
                elif inside:
                    key, _, rest = line.partition(":")
                    if key == "Rss":
                        mapped = int(rest.split()[0])
                    elif key in ("AnonHugePages", "ShmemPmdMapped", "FilePmdMapped"):
                        huge += int(rest.split()[0])
                    elif key in ("Private_Hugetlb", "Shared_Hugetlb"):
                        hugetlb += int(rest.split()[0])
    except OSError:
        pass
    return mapped + hugetlb, huge + hugetlb


# ---------------------------------------------------------------------------
# HugePage (hugetlb) backing and its NUMA placement
#
# THP is best-effort; a large hugetlb reservation elsewhere on the host starves
# it of order-9 blocks. memfd_create(MFD_HUGETLB) draws from the reserved pool
# instead: the mapping is hugepage-aligned and either fully backed or it fails.
# hugetlb keeps its mempolicy per VMA and allocates at fault time, so the pages
# must be mbind-ed and pre-faulted here, in the process that owns the mapping.
# ---------------------------------------------------------------------------
_HUGETLB_DEFAULT_SIZE = 2 << 20
_MPOL_PREFERRED = 1
_MPOL_INTERLEAVE = 3
_NUMA_SYSCALLS = {
    "x86_64": {"mbind": 237, "move_pages": 279},
    "aarch64": {"mbind": 235, "move_pages": 239},
}


@functools.cache
def _hugetlb_page_size() -> int:
    """Default HugePage size, i.e. the unit memfd(MFD_HUGETLB) hands out."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("Hugepagesize:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return _HUGETLB_DEFAULT_SIZE


def _hugepages_free_per_node(nodes) -> dict[int, int]:
    """Free HugePages of the default size on each node (-1 when unreadable)."""
    size_kb = _hugetlb_page_size() // 1024
    free = {}
    for n in nodes:
        try:
            with open(
                f"/sys/devices/system/node/node{n}/hugepages/"
                f"hugepages-{size_kb}kB/free_hugepages"
            ) as f:
                free[n] = int(f.read().strip())
        except (OSError, ValueError):
            free[n] = -1
    return free


def _parse_node_list(spec: str) -> list[int]:
    nodes = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, _, hi = part.partition("-")
            nodes.extend(range(int(lo), int(hi) + 1))
        else:
            nodes.append(int(part))
    return sorted(set(nodes))


@functools.cache
def _mems_allowed() -> tuple[int, ...]:
    """NUMA nodes this process may allocate from, per /proc/self/status."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Mems_allowed_list:"):
                    return tuple(_parse_node_list(line.partition(":")[2]))
    except (OSError, ValueError):
        pass
    return ()


@functools.cache
def _numa_nodes_for_tables() -> tuple[int, ...]:
    """Nodes the host tables may use, from SGLANG_DSV41_ENGRAM_HOST_TABLE_NUMA.
    Empty disables placement (keep whatever policy was inherited)."""
    spec = envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_NUMA.get().strip().lower()
    if spec in ("off", "none", "0", ""):
        return ()
    if os.uname().machine not in _NUMA_SYSCALLS:
        logger.warning(
            "engram host table: no mbind syscall numbers for %s; NUMA placement off",
            os.uname().machine,
        )
        return ()
    allowed = _mems_allowed()
    if spec == "auto":
        return allowed
    requested = _parse_node_list(spec)
    nodes = tuple(n for n in requested if n in allowed)
    dropped = sorted(set(requested) - set(nodes))
    if dropped:
        logger.warning(
            "engram host table: NUMA nodes %s are not in Mems_allowed %s; ignored",
            dropped,
            list(allowed),
        )
    return nodes


@functools.cache
def _libc_numa() -> ctypes.CDLL:
    lib = ctypes.CDLL("libc.so.6", use_errno=True)
    lib.syscall.restype = ctypes.c_long
    return lib


def _nodemask(nodes):
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    words = max(nodes) // bits + 1
    mask = (ctypes.c_ulong * words)()
    for n in nodes:
        mask[n // bits] |= 1 << (n % bits)
    # The kernel reads maxnode - 1 bits.
    return mask, ctypes.c_ulong(words * bits + 1)


def _mbind(addr: int, length: int, nodes, mode: int) -> None:
    """mbind [addr, addr+length) to ``nodes``. Raises OSError on failure."""
    mask, maxnode = _nodemask(nodes)
    lib = _libc_numa()
    nr = _NUMA_SYSCALLS[os.uname().machine]["mbind"]
    ctypes.set_errno(0)
    if lib.syscall(
        ctypes.c_long(nr),
        ctypes.c_void_p(addr),
        ctypes.c_ulong(length),
        ctypes.c_int(mode),
        mask,
        maxnode,
        ctypes.c_uint(0),
    ):
        err = ctypes.get_errno()
        raise OSError(err, f"mbind: {os.strerror(err)}")


def _page_nodes(addrs) -> list[int]:
    """NUMA node backing each address (negative errno when not populated),
    via move_pages(2) with no destination, i.e. a pure query."""
    n = len(addrs)
    if not n:
        return []
    pages = (ctypes.c_void_p * n)(*addrs)
    status = (ctypes.c_int * n)()
    lib = _libc_numa()
    nr = _NUMA_SYSCALLS[os.uname().machine]["move_pages"]
    ctypes.set_errno(0)
    if lib.syscall(
        ctypes.c_long(nr),
        ctypes.c_int(0),
        ctypes.c_ulong(n),
        pages,
        None,
        status,
        ctypes.c_int(0),
    ):
        err = ctypes.get_errno()
        raise OSError(err, f"move_pages: {os.strerror(err)}")
    return list(status)


def _gpu_numa_node() -> Optional[int]:
    """NUMA node of this rank's GPU, or None when it cannot be determined."""
    try:
        # Imported lazily: numa_utils pulls in ServerArgs, and this module is
        # imported from the model definition.
        from sglang.srt.utils.numa_utils import _query_numa_node_for_gpu

        found = _query_numa_node_for_gpu(torch.cuda.current_device())
    except Exception as e:  # noqa: BLE001
        logger.debug("engram host table: GPU NUMA query failed: %s", e)
        return None
    return found[0] if found else None


def _table_numa_plan(layout: str, nbytes: int) -> tuple[list[tuple[int, int, int]], int]:
    """Plan the NUMA placement of one table.

    Returns ``([(offset, length, node), ...], mode)``:
      * ``per_rank``: the whole shard on this rank's GPU node, so the GPU reads
        it over its own root complex. With one rank per GPU and the GPUs split
        evenly over the nodes, the tables are spread evenly too.
      * ``shared``: one table serves the whole TP group, so no single node is
        right; split it into equal HugePage-aligned regions, one per node.
    Empty when placement is off or there is only one usable node.
    """
    nodes = _numa_nodes_for_tables()
    if not nodes:
        return [], _MPOL_PREFERRED
    if layout == "per_rank":
        node = _gpu_numa_node()
        if node is None or node not in nodes:
            if len(nodes) < 2:
                return [], _MPOL_PREFERRED
            # No GPU affinity: fall back to an even, deterministic split.
            parallel = get_parallel()
            node = nodes[parallel.tp_rank * len(nodes) // max(1, parallel.tp_size)]
        return [(0, nbytes, node)], _MPOL_PREFERRED
    if len(nodes) < 2:
        return [], _MPOL_PREFERRED
    page = _hugetlb_page_size()
    total_pages = nbytes // page
    if total_pages < len(nodes):
        return [], _MPOL_PREFERRED
    bounds = [0]
    for i in range(1, len(nodes)):
        bounds.append(((total_pages * i + len(nodes) // 2) // len(nodes)) * page)
    bounds.append(nbytes)
    return (
        [
            (bounds[i], bounds[i + 1] - bounds[i], nodes[i])
            for i in range(len(nodes))
            if bounds[i + 1] > bounds[i]
        ],
        _MPOL_PREFERRED,
    )


_page_cache_dropped = False


def drop_checkpoint_page_cache() -> tuple[int, int]:
    """posix_fadvise(DONTNEED) on the checkpoint files; returns (files, bytes)."""
    try:
        model_path = get_model().model_path
    except (ValueError, AttributeError):
        # No published runtime context (unit tests, offline tools): nothing to drop.
        return 0, 0
    files, nbytes = 0, 0
    for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            nbytes += os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            files += 1
        finally:
            os.close(fd)
    return files, nbytes


def _drop_page_cache_once(reason: str) -> None:
    global _page_cache_dropped
    if _page_cache_dropped:
        return
    _page_cache_dropped = True
    files, nbytes = drop_checkpoint_page_cache()
    logger.info(
        "engram host table: dropped the page cache of %d checkpoint files (%.0f GiB) %s",
        files,
        nbytes / 2**30,
        reason,
    )


@functools.cache
def _hip_runtime() -> ctypes.CDLL:
    """
    torch.cuda.cudart() does not expose hipHostGetDevicePointer, so call it
    through ctypes to map a registered host address to its device address.
    """
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in the current process")
    lib = ctypes.CDLL(path)
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return lib


def _registered_device_ptr(host_ptr: int) -> int:
    """
    Address kernels must use for registered host memory.
    UVA makes it the host address on CUDA; HIP may map it elsewhere.
    """
    if not _is_hip:
        return host_ptr
    device_ptr = ctypes.c_void_p()
    err = _hip_runtime().hipHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)
    if err != 0 or not device_ptr.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed: {err}")
    return device_ptr.value


class _HostTable:
    """Host-memory backing for one engram table ('shared' or 'per_rank' layout).

    Lives for the whole process: the mapping, the memfd and the cudaHostRegister
    pin are never released because the table is read by every forward.
    """

    def __init__(
        self,
        layout: str,
        nbytes: int,
        name: str,
        group,
        *,
        register_in_slabs: bool = False,
    ):
        if layout not in ("shared", "per_rank"):
            raise ValueError(
                f"Invalid SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT={layout!r}; expected "
                "'shared' or 'per_rank'"
            )
        self.layout = layout
        self.group = group
        self.dirty = False
        self.hugetlb = False
        self.numa_plan: list[tuple[int, int, int]] = []
        if envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_HUGETLB.get():
            try:
                self._map_hugetlb(nbytes, name)
            except Exception as e:  # noqa: BLE001
                logger.warning(
                    "engram host table %s: HugePage backing failed (%s); falling "
                    "back to transparent huge pages. Reserve enough HugePages "
                    "(vm.nr_hugepages, per NUMA node) to use the HugePage path.",
                    name,
                    e,
                )
        if not self.hugetlb:
            self._map_thp(nbytes, name)
        nbytes = self.nbytes
        if layout == "shared":
            # Every rank holds the fd before rank 0 continues; the /proc path only
            # resolves while rank 0 keeps its descriptor.
            group.barrier()
        # Register either backing once, in bounded slabs for per-rank tables.
        # Slab boundaries must follow the page size of the selected mapping.
        page_size = _hugetlb_page_size() if self.hugetlb else _THP_SIZE
        slab_bytes = (
            max(1, (64 << 20) // page_size) * page_size
            if register_in_slabs
            else nbytes
        )
        self._registered_host_regions = []
        for offset in range(0, nbytes, slab_bytes):
            size = min(slab_bytes, nbytes - offset)
            ptr = self.bytes.data_ptr() + offset
            err = torch.cuda.cudart().cudaHostRegister(ptr, size, 0)
            if int(err) != 0:
                for registered_ptr, _ in reversed(self._registered_host_regions):
                    torch.cuda.cudart().cudaHostUnregister(registered_ptr)
                # The enum may print "cudaError.???"; retain its numeric code.
                raise RuntimeError(
                    f"cudaHostRegister slab offset={offset} size={size} failed: "
                    f"cudaError {int(err)}"
                )
            self._registered_host_regions.append((ptr, size))
        self.device_ptr = _registered_device_ptr(self.bytes.data_ptr())

    def _map_thp(self, nbytes: int, name: str) -> None:
        """Transparent-huge-page backing (best effort, the original path).

        Both ends of the registered range must sit on a THP boundary.
        cudaHostRegister pins at the page size actually backing the range, so
        on a MADV_HUGEPAGE mapping it works in 2 MiB units: an unaligned start
        or length makes it round outside the VMA and fail with
        cudaErrorInvalidValue (1), depending on what happens to be mapped
        next. mmap only guarantees 4 KiB, so over-allocate one THP and
        register an aligned subrange. Alignment is also what lets the whole
        table be THP-backed rather than all but the first partial chunk.
        """
        self.nbytes = nbytes = -(-nbytes // _THP_SIZE) * _THP_SIZE
        mapped = nbytes + _THP_SIZE
        if self.layout == "shared":
            self.fd = self._open_shared_fd(mapped, name)
            self.mm = mmap.mmap(
                self.fd,
                mapped,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        else:
            self.fd = None
            self.mm = mmap.mmap(
                -1,
                mapped,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        # Advisory before the first touch: pages are allocated huge at fault time.
        self.mm.madvise(mmap.MADV_HUGEPAGE)
        whole = torch.frombuffer(self.mm, dtype=torch.uint8)
        offset = -whole.data_ptr() % _THP_SIZE
        if self.layout == "shared":
            offsets = [
                self.group.broadcast_object(
                    offset if self.group.rank_in_group == rank else None, src=rank
                )
                for rank in range(self.group.world_size)
            ]
            if len(set(offsets)) != 1:
                raise RuntimeError(
                    "Shared Engram THP mappings have different file offsets; "
                    "use reserved HugePages for a consistently aligned table."
                )
        # A view, so the mapping stays alive with the tensor.
        self.bytes = whole[offset : offset + nbytes]
        if self.layout == "per_rank":
            # Cached checkpoint pages, left by a previous server or by the loader,
            # make the 512 MiB huge-page faults fall back, so empty them first.
            _drop_page_cache_once("before pre-faulting the per-rank shard")
            np.frombuffer(self.mm, dtype=np.uint8)[:: mmap.PAGESIZE] = 0

    def _map_hugetlb(self, nbytes: int, name: str) -> None:
        """Reserved-HugePage backing: memfd(MFD_HUGETLB), mbind, pre-fault.

        The mapping is hugepage-aligned and hugepage-sized, so no over-allocate-
        and-realign dance and no MADV_HUGEPAGE lottery: the pages come from the
        reserved pool or ftruncate/mmap fails. Dropping the checkpoint page cache
        is unnecessary too, since the pool is not shared with reclaimable memory.
        """
        if not hasattr(os, "MFD_HUGETLB"):
            raise RuntimeError("os.memfd_create lacks MFD_HUGETLB on this Python")
        page = _hugetlb_page_size()
        self.nbytes = nbytes = -(-nbytes // page) * page
        plan, mode = _table_numa_plan(self.layout, nbytes)
        self._check_hugepages_available(plan, nbytes, name)
        flags = os.MFD_HUGETLB | os.MFD_CLOEXEC
        if self.layout == "shared":
            self.fd = self._open_shared_fd(nbytes, name, flags=flags)
        else:
            self.fd = os.memfd_create(name, flags)
            os.ftruncate(self.fd, nbytes)
        self.mm = mmap.mmap(
            self.fd,
            nbytes,
            flags=mmap.MAP_SHARED,
            prot=mmap.PROT_READ | mmap.PROT_WRITE,
        )
        whole = torch.frombuffer(self.mm, dtype=torch.uint8)
        base = whole.data_ptr()
        if base % page:
            raise RuntimeError(
                f"HugePage mapping at {base:#x} is not {page}-aligned"
            )
        self.bytes = whole[:nbytes]
        # hugetlb stores the policy on the VMA and allocates at fault time, so
        # mbind must come before the first touch and the fault must happen here.
        # Only rank 0 faults a shared table in; every rank faults its own shard.
        self.numa_plan = self._bind_numa(base, plan, mode, name)
        if self.layout != "shared" or self.group.rank_in_group == 0:
            self._prefault(base, nbytes, page)
        self.hugetlb = True

    def _check_hugepages_available(self, plan, nbytes: int, name: str) -> None:
        """Warn before the allocation when a node's HugePage pool is short.

        ftruncate reserves from the global pool, so a short node is not an error
        yet: MPOL_PREFERRED spills to the others. The warning is what tells an
        operator that the per-node reservation needs fixing.
        """
        page = _hugetlb_page_size()
        needed = {}
        for _, length, node in plan or []:
            needed[node] = needed.get(node, 0) + -(-length // page)
        free = _hugepages_free_per_node(needed)
        for node, need in sorted(needed.items()):
            if 0 <= free[node] < need:
                logger.warning(
                    "engram host table %s: node %d has %d free HugePages but its "
                    "region needs %d; the excess spills to other nodes "
                    "(raise /sys/devices/system/node/node%d/hugepages/"
                    "hugepages-%dkB/nr_hugepages)",
                    name,
                    node,
                    free[node],
                    need,
                    node,
                    page // 1024,
                )

    def _bind_numa(self, base: int, plan, mode: int, name: str):
        """mbind each planned region; returns the regions actually bound."""
        if not plan:
            return []
        bound = []
        for offset, length, node in plan:
            try:
                _mbind(base + offset, length, [node], mode)
            except OSError as e:
                logger.warning(
                    "engram host table %s: mbind(node %d) failed: %s; keeping the "
                    "inherited policy (docker may need --cap-add SYS_NICE)",
                    name,
                    node,
                    e,
                )
                return []
            bound.append((offset, length, node))
        return bound

    @staticmethod
    def _prefault(base: int, nbytes: int, page: int) -> None:
        """Fault in one page per HugePage so the mbind policy is applied.

        A read fault is enough and never dirties the table, so this is safe for
        the shared layout where other ranks map the same object.
        """
        for offset in range(0, nbytes, page):
            ctypes.c_uint8.from_address(base + offset).value  # noqa: B018

    def _numa_placement_str(self) -> str:
        """Observed node of each region's first page, for the startup log."""
        if not self.numa_plan:
            return ""
        base = self.bytes.data_ptr()
        try:
            found = _page_nodes([base + offset for offset, _, _ in self.numa_plan])
        except OSError:
            return ""
        return ", ".join(
            f"{length / 2**30:.1f} GiB@node{node}"
            + ("" if seen == node else f"(actually node{seen})" if seen >= 0 else "(unpopulated)")
            for (_, length, node), seen in zip(self.numa_plan, found)
        )

    def _open_shared_fd(self, nbytes: int, name: str, flags: int = 0) -> int:
        owner = None
        if self.group.rank_in_group == 0:
            fd = os.memfd_create(name, flags)
            os.ftruncate(fd, nbytes)
            owner = (os.getpid(), fd)
        pid, owner_fd = self.group.broadcast_object(owner, src=0)
        if self.group.rank_in_group == 0:
            return fd
        try:
            return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
        except OSError as e:
            raise RuntimeError(
                "engram host table: cannot open rank 0's memfd through /proc; the "
                "TP ranks must share a PID namespace"
            ) from e

    def _collapse(self, tries: int = 3) -> None:
        """Synchronously fold whatever is still on base pages into huge pages.
        Anonymous memory only; shmem obeys shmem_enabled and refuses."""
        MADV_COLLAPSE = 25  # Linux >= 6.1; not in Python's mmap module
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        for attempt in range(tries):
            rc = libc.madvise(
                ctypes.c_void_p(self.bytes.data_ptr()),
                ctypes.c_size_t(self.nbytes),
                MADV_COLLAPSE,
            )
            if rc == 0:
                return
            err = ctypes.get_errno()
            if (
                err != errno.EAGAIN or attempt == tries - 1
            ):  # EAGAIN is the only one worth retrying
                logger.info("engram host table: MADV_COLLAPSE errno %d", err)
                return
            time.sleep(1.0)

    def finish_load(self, label: str):
        if not self.dirty:
            return
        self.dirty = False
        if self.layout == "shared":
            self.group.barrier()
        mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        if (
            not self.hugetlb
            and self.layout == "per_rank"
            and huge_kb < mapped_kb * 0.98
        ):
            # The loader's own reads refilled the page cache; empty it again so the
            # collapse can find contiguous memory. Only THP can be collapsed;
            # hugetlb pages are already the right size or the mapping failed.
            drop_checkpoint_page_cache()
            self._collapse()
            mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        pct = 100.0 * huge_kb / mapped_kb if mapped_kb else 0.0
        placement = self._numa_placement_str() if self.hugetlb else ""
        msg = (
            f"engram host table {label}: layout={self.layout}, "
            f"backing={'hugetlb' if self.hugetlb else 'thp'}, "
            f"{mapped_kb / 2**10:.0f} MiB resident, {huge_kb / 2**10:.0f} MiB in huge pages "
            f"({pct:.0f}%)" + (f", NUMA: {placement}" if placement else "")
        )
        if huge_kb == 0:
            knob = "shmem_enabled" if self.layout == "shared" else "enabled"
            logger.warning(
                "%s. No huge pages: expect ~10x slower lookups (one TLB miss per row); "
                "transparent_hugepage/%s is '%s'. Reserve HugePages and set "
                "SGLANG_DSV41_ENGRAM_HOST_TABLE_HUGETLB=1 to stop depending on THP.",
                msg,
                knob,
                _thp_mode(knob) or "unreadable",
            )
        else:
            logger.info(msg)


class EngramEmbedding(nn.Module):
    """One layer's fp8 hash table with e8m0 block scales, dequantized on lookup.

    Rows are sharded over the TP group in device memory; with
    SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE they live in host memory instead, as
    one shared copy or one shard per rank (see _HostTable). Loading is sharded
    in every layout: a rank writes only its own row range.

    The per-rank host CP path gathers rank-concatenated hash IDs and directly
    reduce-scatters owned rows when TP and CP membership/rank order match.
    Other paths retain their collectives; host registration keeps THP alignment.
    """

    def __init__(self, num_embeddings: int, dim: int, layer_id: int):
        super().__init__()
        self.dim = dim
        self.num_embeddings = num_embeddings
        parallel = get_parallel()
        self.tp_size = parallel.tp_size
        tp_rank = parallel.tp_rank
        self.row_start = num_embeddings * tp_rank // self.tp_size
        row_end = num_embeddings * (tp_rank + 1) // self.tp_size
        self.rows = row_end - self.row_start
        self.host_table: Optional[_HostTable] = None
        if envs.SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE.get():
            self._init_host_table(num_embeddings, dim, layer_id)
        else:
            self.weight = nn.Parameter(
                torch.empty(self.rows, dim, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(
                    self.rows, dim // FP8_BLOCK_SIZE, dtype=torch.float8_e8m0fnu
                ),
                requires_grad=False,
            )
        self.weight.weight_loader = self._load_rows
        self.scale.weight_loader = self._load_rows

    def _init_host_table(self, num_embeddings: int, dim: int, layer_id: int):
        layout = envs.SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT.get()
        n = num_embeddings if layout == "shared" else self.rows
        w_bytes = n * dim
        s_bytes = n * (dim // FP8_BLOCK_SIZE)
        self.host_table = _HostTable(
            layout,
            max(1, w_bytes + s_bytes),  # mmap requires storage even for an empty shard.
            f"sglang_engram_{layer_id}",
            get_parallel().tp_group,
            register_in_slabs=is_cuda(),
        )
        raw = self.host_table.bytes[: w_bytes + s_bytes]
        weight = raw[:w_bytes].view(torch.float8_e4m3fn).view(n, dim)
        scale = raw[w_bytes:].view(torch.float8_e8m0fnu).view(n, dim // FP8_BLOCK_SIZE)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)
        device_ptr = self.host_table.device_ptr
        self._host_table_ptrs = (device_ptr, device_ptr + w_bytes)

    @property
    def _shared(self) -> bool:
        return self.host_table is not None and self.host_table.layout == "shared"

    def _table_ptrs(self) -> tuple[int, int]:
        if self.host_table is None:
            return self.weight.data_ptr(), self.scale.data_ptr()
        return self._host_table_ptrs

    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        rows = slice(self.row_start, self.row_start + self.rows)
        if self._shared:
            param.data[rows].copy_(loaded_weight[rows])
        else:
            param.data.copy_(loaded_weight[rows])
        if self.host_table is not None:
            self.host_table.dirty = True

    def finish_load(self, label: str):
        """Collective in the shared layout: every rank calls it after loading."""
        if self.host_table is not None:
            self.host_table.finish_load(label)

    def forward(
        self,
        indices: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        if self._shared:
            if indices.shape[0] == 0:
                return self._empty(indices)
            out = self._empty(indices)
            engram_gather(
                *self._table_ptrs(),
                indices.reshape(-1),
                out.view(-1, self.dim),
                self.dim,
                FP8_BLOCK_SIZE,
                row_hi=self.num_embeddings,
            )
            return out
        if cp_all_tokens and self.tp_size > 1:
            # CP all-gather concatenates each rank's local hash IDs; it does
            # not reconstruct globally interleaved token order.
            parallel = get_parallel()
            local_rows = indices.shape[0]
            all_indices = indices.new_empty(
                (parallel.attn_cp_size * local_rows, *indices.shape[1:])
            )
            attn_cp_all_gather_into_tensor(all_indices, indices.contiguous())
            if (
                self.host_table is not None
                and self.host_table.layout == "per_rank"
                and is_cuda()
                and indices.is_cuda
                and parallel.attn_cp_size == self.tp_size
                and parallel.tp_group.world_size == self.tp_size
                and parallel.tp_group.ranks == parallel.attn_cp_group.ranks
                and parallel.tp_group.rank_in_group == parallel.attn_cp_rank
            ):
                local = self._empty(indices)
                if local_rows == 0:
                    return local
                # Each hash row has exactly one owning TP shard, with all
                # other shards contributing zeros. Equal TP/CP rank order
                # makes RS the same sum and contiguous slice as the fallback.
                values = self._owned_rows(all_indices)
                parallel.tp_group.reduce_scatter_tensor(
                    local.view(local_rows, -1),
                    values.view(parallel.attn_cp_size * local_rows, -1),
                )
                return local
            start = parallel.attn_cp_rank * local_rows
            return self._lookup(all_indices)[start : start + local_rows]
        if self.tp_size > 1 and get_parallel().attn_dp_size > 1:
            return self._dp_sharded_lookup(indices, forward_batch)
        return self._lookup(indices)

    def _lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """Lookup when every TP rank holds the same indices: the device and
        per-rank host shards zero unowned rows and the all-reduce reassembles."""
        if indices.shape[0] == 0:
            return self._empty(indices)
        values = self._owned_rows(indices)
        if self.tp_size > 1:
            values = self._reduce_owned_rows(values)
        return values

    def _reduce_owned_rows(self, values: torch.Tensor) -> torch.Tensor:
        if _is_hip and values.is_cuda:
            # Integer addition preserves all BF16 bits because exactly one shard owns each row.
            inplace_all_reduce(
                values.view(torch.int32), group_name=get_parallel().tp_group.unique_name
            )
            return values
        return tensor_model_parallel_all_reduce(values)

    def _empty(self, indices: torch.Tensor) -> torch.Tensor:
        return torch.empty(
            *indices.shape, self.dim, dtype=torch.bfloat16, device=indices.device
        )

    def _owned_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """Rows of `indices` this rank's shard holds, zero for the rest."""
        if self.rows == 0:
            return self._empty(indices).zero_()
        if self.host_table is None and not _cuda_kernels(indices):
            local = indices - self.row_start
            owned = (local >= 0) & (local < self.rows)
            local = local.masked_fill(~owned, 0)
            rows = self.weight[local].float().unflatten(-1, (-1, FP8_BLOCK_SIZE))
            values = (rows * self.scale[local].float().unsqueeze(-1)).flatten(-2)
            return values.to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0)
        out = self._empty(indices)
        engram_gather(
            *self._table_ptrs(),
            indices.reshape(-1),
            out.view(-1, self.dim),
            self.dim,
            FP8_BLOCK_SIZE,
            row_lo=self.row_start,
            row_hi=self.row_start + self.rows,
        )
        return out

    def _dp_sharded_lookup(
        self, indices: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> torch.Tensor:
        """Gather DP ranks' indices before looking up TP-sharded rows."""
        assert forward_batch is not None, "the DP engram lookup needs the batch"
        if os.environ.get("SGLANG_SM120_ENGRAM_P2P_EXCHANGE", "0") == "1":
            from sglang.srt.layers.engram_sm120_p2p import sm120_engram_p2p_lookup

            p2p_rows = sm120_engram_p2p_lookup(
                self, indices, forward_batch
            )  # opt-in: fetch the rows point to point
            if p2p_rows is not None:
                return p2p_rows
        rows = get_global_dp_buffer_len()
        ids_global = torch.empty(
            (rows, *indices.shape[1:]), dtype=indices.dtype, device=indices.device
        )
        # The MAX_LEN gather may zero its local input in place, hence the clone.
        dp_gather_replicate(ids_global, indices.clone(), forward_batch)
        if rows == 0:
            return self._empty(indices)
        values = self._owned_rows(ids_global).view(rows, -1)
        local = torch.empty(
            (indices.shape[0], values.shape[1]),
            dtype=values.dtype,
            device=values.device,
        )
        padding = forward_batch.dp_padding_mode
        if (
            padding is not None
            and padding.is_max_len()
            and self.tp_size == get_parallel().attn_dp_size
            and rows == self.tp_size * local.shape[0]
        ) or is_dp_gatherv_active():
            if _is_hip and values.is_cuda:
                dp_reduce_scatter_tensor(
                    local.view(torch.int32), values.view(torch.int32)
                )
            else:
                dp_reduce_scatter_tensor(local, values)
        else:
            dp_scatter(local, self._reduce_owned_rows(values), forward_batch)
        return local.view(*indices.shape, self.dim)


def engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
) -> torch.Tensor:
    """x [T, hc_mult, dim]; kv [T, (hc_mult + 1) * dim] holds one key per hc copy
    followed by the shared value. Adds the gated value to every copy."""
    if (
        _cuda_kernels(x)
        and x.ndim == 3
        and kv.shape == (x.shape[0], (x.shape[1] + 1) * x.shape[2])
        and x.dtype == kv.dtype
        and x.dtype in (torch.bfloat16, torch.float32)
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() for t in (x, kv, q_weight, k_weight))
    ):
        return fused_engram_gate(x, kv, q_weight, k_weight, eps, clamp_value)
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    h = x.float()
    # Normalized per (token, hc copy) over dim, not jointly over the copies.
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    # Signed square root before the sigmoid, matching the training kernel.
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp_value).sqrt(), dot))
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


class Engram(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        layout: EngramLayout,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        dim, hc_mult = config.hidden_size, config.hc_mult
        self.embed = EngramEmbedding(
            layout.num_embeddings[self.layer_hash_index], layout.head_dim, layer_id
        )
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = ReplicatedLinear(
            n_hash_cols * layout.head_dim,
            dim * (hc_mult + 1),
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wkv", prefix),
        )
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)

    def prepare_rows(
        self,
        hash_ids: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        """Gather and dequantize rows, including collectives on idle DP ranks."""
        return self.embed(hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)

    def apply_rows(self, x: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Project and gate prepared rows on the residual's consumer stream."""
        if x.shape[0] == 0:
            # The MXFP8 quantize behind wkv rejects an empty M.
            return x
        kv, _ = self.wkv(rows.flatten(-2))
        return engram_gate(
            x, kv, self.q_weight, self.k_weight, self.eps, self.clamp_value
        )

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        """x [T, hc_mult, dim]; hash_ids [T, n_hash_cols] for this layer."""
        # The lookup runs first even for an idle DP-attention batch: under DP
        # attention it is a collective every rank has to join.
        rows = self.prepare_rows(
            hash_ids, forward_batch, cp_all_tokens=cp_all_tokens
        )
        return self.apply_rows(x, rows)


class EngramRowPrefetcher:
    """A row-only producer stream; all results belong to the current forward."""

    def __init__(self, stream: torch.cuda.Stream):
        self.stream = stream

    def start(
        self,
        engram: Engram,
        hash_ids_for_layer: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if not torch.cuda.is_current_stream_capturing():
                hash_ids_for_layer.record_stream(self.stream)
            return engram.prepare_rows(hash_ids_for_layer, forward_batch)

    def wait(self) -> None:
        # Join the outstanding producer before its protected region or consumer.
        torch.cuda.current_stream().wait_stream(self.stream)

    def consume(
        self, engram: Engram, x: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        # The eager allocator must not reuse producer storage while WKV reads
        # it. During capture, the fork/join edges establish the graph lifetime.
        if not torch.cuda.is_current_stream_capturing():
            rows.record_stream(torch.cuda.current_stream())
        return engram.apply_rows(x, rows)
