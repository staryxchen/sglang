"""Bookkeeping for bootstrap rendezvous before decode has reserved KV.

The transfer backend still owns the destination-pointer handshake and abort
draining. This table only joins a completed optimistic prefill with decode's
control endpoint. READY sends are guarded by room identity and never block.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable

@dataclass
class BootstrapRoom:
    owner: object | None = None
    endpoint: tuple[str, int] | None = None
    ready: bool = False
    ready_notified: bool = False
    failed: bool = False
    expires_at: float = 0.0


@dataclass(frozen=True)
class BootstrapReady:
    endpoint: tuple[str, int]
    state: BootstrapRoom


BootstrapNotification = BootstrapReady | tuple[tuple[str, int], bool] | None


class DeferredBootstrap:
    def __init__(self, timeout: float):
        self.timeout = timeout
        self.rooms: dict[int, BootstrapRoom] = {}
        self.lock = threading.Lock()
        self._next_cleanup = 0.0

    def _room(self, room: int) -> BootstrapRoom:
        now = time.monotonic()
        if now >= self._next_cleanup:
            # Active senders own their lifetime. Unmatched endpoints and closed
            # rooms expire, including cancellation before the sender exists.
            self.rooms = {
                key: state
                for key, state in self.rooms.items()
                if state.owner is not None or state.expires_at > now
            }
            self._next_cleanup = now + min(1.0, self.timeout)
        return self.rooms.setdefault(room, BootstrapRoom(expires_at=now + self.timeout))

    @staticmethod
    def _notification(state: BootstrapRoom) -> BootstrapNotification:
        if state.endpoint is not None:
            if state.failed:
                return state.endpoint, True
            if state.owner is not None and state.ready and not state.ready_notified:
                # One readiness message per transfer. Decode must consume it
                # before publishing destinations, so none can trail Success
                # and accidentally admit the next transfer using this room.
                state.ready_notified = True
                return BootstrapReady(state.endpoint, state)
        return None

    def open(self, room: int, owner: object) -> BootstrapRoom | None:
        with self.lock:
            state = self._room(room)
            if state.owner is not None:
                return None
            state.owner = owner
            return state

    def register(self, room: int, endpoint: tuple[str, int]) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.endpoint is not None and state.endpoint != endpoint:
                # A room identifies one request, not a reusable allocation slot.
                # Reject another receiver without replacing the first endpoint.
                return endpoint, True
            state.endpoint = endpoint
            return self._notification(state)

    def complete(self, room: int, owner: object) -> BootstrapNotification:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner or state.failed:
                return None
            state.ready = True
            return self._notification(state)

    def fail(self, room: int) -> BootstrapNotification:
        with self.lock:
            state = self._room(room)
            if state.failed:
                return None
            state.failed = True
            return self._notification(state)

    def fail_notification(
        self,
        room: int,
        expected: BootstrapRoom | None,
        mark_local_failed: Callable[[], None],
    ) -> bool:
        with self.lock:
            state = self.rooms.get(room)
            if state is not expected:
                return False
            if state is None:
                state = self._room(room)
            state.failed = True
            if state.owner is None:
                state.expires_at = time.monotonic() + self.timeout
            mark_local_failed()
            return True

    def send_if_current(
        self,
        room: int,
        ready: BootstrapReady,
        failed: bool,
        send_nowait: Callable[[], None],
    ) -> None:
        with self.lock:
            state = self.rooms.get(room)
            if state is ready.state and state.failed == failed:
                send_nowait()

    def fail_ready(
        self, room: int, ready: BootstrapReady, mark_local_failed: Callable[[], None]
    ) -> bool:
        with self.lock:
            state = self.rooms.get(room)
            if state is not ready.state or state.failed:
                return False
            state.failed = True
            mark_local_failed()
            return True

    def close(
        self, room: int, owner: object, *, success: bool = False
    ) -> tuple[tuple[str, int], bool] | None:
        with self.lock:
            state = self.rooms.get(room)
            if state is None or state.owner is not owner:
                return None
            if success and not state.failed:
                # The caller clears transport state before sending Success.
                # Only then can decode reuse this room for recomputation.
                del self.rooms[room]
                return (state.endpoint, False) if state.endpoint is not None else None
            state.owner = None
            already_failed = state.failed
            state.failed = True
            state.expires_at = time.monotonic() + self.timeout
            # Retain a bounded tombstone: a late endpoint must not wait forever
            # or attach to a second request using the same bootstrap room.
            return None if already_failed else self._notification(state)


@dataclass
class PrefillReady:
    """Join readiness from every mapped source rank before D allocates KV."""

    expected_ranks: frozenset[int]
    ready_ranks: set[int] = field(default_factory=set)

    def record(self, rank: int) -> bool:
        if rank not in self.expected_ranks:
            return False
        self.ready_ranks.add(rank)
        return bool(self.expected_ranks) and self.ready_ranks == self.expected_ranks
