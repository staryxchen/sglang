"""Incremental V4.1 image metadata queues, independent of embedding storage.

Positions refer to the unsplit, flattened forward batch. The caller checks the
normal embedding LRU at every actual use; a prefetched image can be evicted.
"""

from __future__ import annotations

import heapq
import itertools
import weakref
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass(frozen=True)
class Occurrence:
    oid: tuple
    key: tuple
    item: Any
    shape: tuple[int, int]
    start: int
    end: int

    @property
    def patches(self) -> int:
        return self.shape[0] * self.shape[1]


@dataclass(frozen=True)
class Piece:
    key: tuple
    src: int
    dst: int
    count: int
    oid: tuple


@dataclass
class RequestQueue:
    rid: str
    generation: int
    mm_ref: weakref.ReferenceType
    items_id: int
    item_count: int
    occurrences: tuple[Occurrence, ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]
    by_key: dict[tuple, tuple[int, ...]]
    current_index: int = 0
    current_end: int = 0
    future_index: int = 0
    ready: set[int] = field(default_factory=set)

    def advance_future(self, first: int) -> None:
        # Drop metadata marks only when their prefix has passed. No cache entry
        # is retained or released here.
        while self.future_index < first or self.future_index in self.ready:
            self.ready.discard(self.future_index)
            self.future_index += 1

    def mark_ready(self, key: tuple) -> None:
        self.ready.update(
            index for index in self.by_key.get(key, ()) if index >= self.future_index
        )
        self.advance_future(self.future_index)


@dataclass
class ImagePlan:
    required: tuple[Occurrence, ...]
    pieces: tuple[Piece, ...]
    token_count: int
    _active: tuple[tuple[RequestQueue, int], ...]
    _stats: dict

    def mark_ready(self, occurrence: Occurrence) -> None:
        """Record a selected or cached image as visited for future prefetch.

        This is a scheduling hint, never evidence of a future LRU cache hit.
        Apply after accepting the image for encoding or finding it in the LRU.
        """
        for state, _ in self._active:
            state.mark_ready(occurrence.key)

    @property
    def future(self) -> Iterator[Occurrence]:
        """Merge active request heads by distance from their current chunk end.

        Call ``mark_ready`` for accepted images. An unaccepted candidate stays
        eligible next step; terminating iteration does not consume its queue.
        """
        # Iterator deduplication is not an acceptance mark: a yielded image may
        # not fit this step. Only the caller's mark_ready advances persistent
        # state, including for duplicate occurrences in another request.
        seen = {occ.key for occ in self.required}
        cursors = [state.future_index for state, _ in self._active]

        def head(slot):
            state, chunk_end = self._active[slot]
            index = max(cursors[slot], state.future_index)
            while index < len(state.occurrences):
                occ = state.occurrences[index]
                index += 1
                cursors[slot] = index
                self._stats["future_visits"] += 1
                if index - 1 in state.ready:
                    continue
                if occ.key in seen:
                    continue
                return (occ.start - chunk_end, slot, index - 1, occ)
            return None

        heap = [value for slot in range(len(self._active)) if (value := head(slot))]
        heapq.heapify(heap)
        while heap:
            _, slot, _, occurrence = heapq.heappop(heap)
            if occurrence.key not in seen:
                seen.add(occurrence.key)
                yield occurrence
            if following := head(slot):
                heapq.heappush(heap, following)


class ImageQueue:
    """Once-per-request sorted occurrences with weak request lifetimes.

    ``MultimodalInputs`` belongs to the request and is weak-referenceable. The
    queue holds image items but never the containing request/MM object, so
    finish/cancel frees its metadata after in-flight forward snapshots retire.
    """

    def __init__(self, namespace: str = "dsv41_vision"):
        self.namespace = namespace
        self.requests: dict[str, RequestQueue] = {}
        self._generations = itertools.count()
        self.stats = dict(
            registered_requests=0,
            registered_occurrences=0,
            current_visits=0,
            future_visits=0,
            retractions=0,
        )

    def close(self, rid: str) -> None:
        self.requests.pop(str(rid), None)

    def clear(self) -> None:
        self.requests.clear()

    def _register(self, rid: str, mm: Any) -> RequestQueue:
        state = self.requests.get(rid)
        if (
            state is not None
            and state.mm_ref() is mm
            and state.items_id == id(mm.mm_items)
            and state.item_count == len(mm.mm_items)
        ):
            return state

        generation = next(self._generations)
        occurrences = []
        for index, item in enumerate(mm.mm_items):
            if item is None:
                continue
            if getattr(item.modality, "name", None) != "IMAGE":
                raise ValueError("V4.1 image queue accepts only image items")
            if len(item.offsets or ()) != 1:
                raise ValueError("V4.1 image queue requires one span per image item")
            start, inclusive_end = item.offsets[0]
            start, end = int(start), int(inclusive_end) + 1
            height, width = int(item.n_vit_h), int(item.n_vit_w)
            if (
                item.hash is None
                or start < 0
                or end <= start
                or min(height, width) <= 0
            ):
                raise ValueError("Invalid V4.1 image queue metadata")
            key = (self.namespace, item.hash, end - start, height, width)
            occurrences.append(
                Occurrence(
                    (rid, generation, index), key, item, (height, width), start, end
                )
            )
        occurrences.sort(key=lambda occ: (occ.start, occ.end, occ.oid[-1]))
        if any(a.end > b.start for a, b in zip(occurrences, occurrences[1:])):
            raise ValueError("Overlapping V4.1 image spans are unsupported")
        by_key = {}
        for index, occ in enumerate(occurrences):
            by_key.setdefault(occ.key, []).append(index)

        owner = weakref.ref(self)

        def release(_):
            queue = owner()
            if queue is not None:
                current = queue.requests.get(rid)
                if current is not None and current.generation == generation:
                    queue.close(rid)

        state = RequestQueue(
            rid=rid,
            generation=generation,
            mm_ref=weakref.ref(mm, release),
            items_id=id(mm.mm_items),
            item_count=len(mm.mm_items),
            occurrences=tuple(occurrences),
            starts=tuple(occ.start for occ in occurrences),
            ends=tuple(occ.end for occ in occurrences),
            by_key={key: tuple(indices) for key, indices in by_key.items()},
        )
        self.requests[rid] = state
        self.stats["registered_requests"] += 1
        self.stats["registered_occurrences"] += len(occurrences)
        return state

    def prepare(self, forward_batch: Any) -> ImagePlan:
        rids = forward_batch.rids
        mm_inputs = forward_batch.mm_inputs
        prefixes = forward_batch.extend_prefix_lens_cpu
        lengths = forward_batch.extend_seq_lens_cpu
        if any(value is None for value in (rids, mm_inputs, prefixes, lengths)):
            raise ValueError(
                "V4.1 image queue requires request IDs and CPU extend metadata"
            )
        if not (len(rids) == len(mm_inputs) == len(prefixes) == len(lengths)):
            raise ValueError("V4.1 image queue batch dimensions do not match")
        if len(set(rids)) != len(rids):
            raise ValueError("V4.1 image queue requires unique request IDs per batch")

        required, pieces, active = {}, [], []
        base = 0
        for rid, mm, start, length in zip(rids, mm_inputs, prefixes, lengths):
            start, length = int(start), int(length)
            if start < 0 or length < 0:
                raise ValueError("V4.1 image queue received a negative token range")
            end = start + length
            if mm is not None and length:
                state = self._register(str(rid), mm)
                rewind = start < state.current_end
                self.stats["retractions"] += int(rewind)
                first = bisect_right(
                    state.ends, start, lo=0 if rewind else state.current_index
                )
                index = first
                while index < len(state.occurrences):
                    occ = state.occurrences[index]
                    if occ.start >= end:
                        break
                    self.stats["current_visits"] += 1
                    lo, hi = max(start, occ.start), min(end, occ.end)
                    pieces.append(
                        Piece(
                            occ.key, lo - occ.start, base + lo - start, hi - lo, occ.oid
                        )
                    )
                    required.setdefault(occ.key, occ)
                    if occ.end > end:
                        break
                    index += 1
                state.current_index, state.current_end = index, end
                future_first = bisect_left(state.starts, end)
                if rewind:
                    # A re-prefill may follow LRU eviction. Reopen the future
                    # metadata queue without rescanning or renumbering items.
                    state.future_index = future_first
                    state.ready.clear()
                else:
                    state.advance_future(future_first)
                active.append((state, end))
            base += length
        return ImagePlan(
            tuple(required.values()), tuple(pieces), base, tuple(active), self.stats
        )
