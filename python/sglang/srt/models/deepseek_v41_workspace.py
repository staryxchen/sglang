"""Storage for mutually exclusive DeepSeek V4.1 CP-TBO collective outputs."""

from __future__ import annotations

from math import prod

import torch


class DSV41CPTBOWorkspace:
    """Step-local child storage, reused only after the existing reader events.

    Attention gathers occupy disjoint slices. ReduceScatter waits for the
    child's expert-ready event, after attention's last readers on compute.
    The next attention gather follows scatter consumption on that same child.
    Oversize requests fall back without replacing still-live storage.
    """

    def __init__(self, device: torch.device, *, capacity_bytes: int):
        if capacity_bytes < 0:
            raise ValueError("CP-TBO workspace capacity must be nonnegative")
        self._device = device
        self._capacity_bytes = capacity_bytes
        self._storage: torch.Tensor | None = None

    @classmethod
    def for_child(cls, hidden, rows, cp_size, swa_width, source_row_bytes):
        gather_rows = rows * cp_size
        swa_bytes = gather_rows * swa_width * hidden.element_size()
        gather_bytes = (
            cls._align(swa_bytes) + gather_rows * source_row_bytes
            if source_row_bytes
            else swa_bytes
        )
        scatter_bytes = rows * hidden.shape[-1] * hidden.element_size()
        return cls(hidden.device, capacity_bytes=max(gather_bytes, scatter_bytes))

    @staticmethod
    def _align(size: int) -> int:
        return (size + 255) // 256 * 256

    def _reserve(self, size: int) -> torch.Tensor | None:
        if size > self._capacity_bytes:
            return None
        if self._storage is None:
            with torch.profiler.record_function("v41.cp_tbo.workspace.allocate"):
                self._storage = torch.empty(
                    self._capacity_bytes, dtype=torch.uint8, device=self._device
                )
        return self._storage

    @staticmethod
    def _view(storage, offset, reference, rows):
        shape = (rows, *reference.shape[1:])
        if storage is None:
            return reference.new_empty(shape)
        size = prod(shape) * reference.element_size()
        return storage[offset : offset + size].view(reference.dtype).view(shape)

    def attention_gathers(self, swa, source, cp_size):
        swa_rows = swa.shape[0] * cp_size
        swa_bytes = swa.numel() * swa.element_size() * cp_size
        if source is None:
            return self._view(self._reserve(swa_bytes), 0, swa, swa_rows), None
        source_offset = self._align(swa_bytes)
        source_bytes = source.numel() * source.element_size() * cp_size
        storage = self._reserve(source_offset + source_bytes)
        return (
            self._view(storage, 0, swa, swa_rows),
            self._view(storage, source_offset, source, source.shape[0] * cp_size),
        )

    def reduce_scatter_output(self, expert_out, cp_size):
        if cp_size <= 0 or expert_out.shape[0] % cp_size:
            raise ValueError("CP-TBO scatter rows must be divisible by CP size")
        rows = expert_out.shape[0] // cp_size
        size = rows * prod(expert_out.shape[1:]) * expert_out.element_size()
        return self._view(self._reserve(size), 0, expert_out, rows)
