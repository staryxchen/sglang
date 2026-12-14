"""Bound scheduler-ordered speculative KV by bytes in the existing Host pool."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle


@dataclass(frozen=True, eq=False)
class _Reservation:
    req: Req
    tokens: int
    nbytes: int
    ticket: int | None = None

    def matches(self, other: _Reservation | None) -> bool:
        return (
            other is not None
            and self.req is other.req
            and self.tokens == other.tokens
            and self.nbytes == other.nbytes
        )


class FlexKVPrefetchWindow:
    queued = False

    def __init__(
        self,
        tokens_per_block: int,
        block_bytes: int,
        *,
        capacity_bytes: int,
        swa_slot_bytes: int = 0,
    ):
        if tokens_per_block <= 0 or block_bytes <= 0 or swa_slot_bytes < 0:
            raise ValueError("Invalid FlexKV prefetch block geometry")
        self.tokens_per_block = tokens_per_block
        self.block_bytes = block_bytes
        self.swa_slot_bytes = swa_slot_bytes
        self.capacity_bytes = max(0, capacity_bytes)
        self._requests: dict[CacheRequestHandle, _Reservation] = {}
        self._capacity_retry_in = 0
        self._other_rejected = {}

    @classmethod
    def from_connector(cls, connector):
        from flexkv.prefetch.budget import resolve_prefetch_budget

        budget = resolve_prefetch_budget(
            connector.model_config,
            connector.cache_config,
            swa_aware=getattr(connector, "_swa_kv_pool", None) is not None,
        )
        return cls(
            budget.tokens_per_block,
            budget.block_bytes,
            capacity_bytes=budget.byte_limit,
            swa_slot_bytes=budget.swa_slot_bytes,
        )

    @property
    def reserved_bytes(self) -> int:
        return sum(entry.nbytes for entry in self._requests.values())

    def contains(self, req: Req) -> bool:
        entry = self._requests.get(req.cache_request_handle)
        return entry is not None and entry.req is req

    def reset(self):
        self._requests.clear()
        self._other_rejected.clear()
        self._capacity_retry_in = 0

    def update(
        self,
        waiting_queue: Collection[Req],
        tree_cache,
        eligible: Callable[[Req], bool] | None = None,
        *,
        observe=True,
    ) -> None:
        """Charge pending tickets, observing capacity only on shared admission rounds."""
        previous = dict(self._requests)
        waiting = {id(req) for req in waiting_queue}
        self._other_rejected = {
            key: req for key, req in self._other_rejected.items() if id(req) in waiting
        }
        if observe:
            if self._capacity_retry_in:
                self._capacity_retry_in -= 1
            observer = getattr(tree_cache, "observe_prefetch_admissions", None)
            snapshots = observer(tuple(previous)) if observer is not None else {}
            for key, entry in tuple(previous.items()):
                snapshot = snapshots.get(key)
                if (
                    snapshot is None
                    or snapshot.ticket != entry.ticket
                    or tree_cache.has_uncommitted_restore(entry.req)
                ):
                    continue
                if snapshot.state in ("capacity_rejected", "other_rejected"):
                    tree_cache.terminate_prefetch(key)
                    previous.pop(key)
                    if snapshot.state == "capacity_rejected":
                        self._capacity_retry_in = 4
                    else:
                        self._other_rejected[key] = entry.req
        selected = {
            key: entry
            for key, entry in previous.items()
            if tree_cache.has_uncommitted_restore(entry.req)
        }
        available = self.capacity_bytes - sum(
            entry.nbytes for entry in selected.values()
        )
        for req in waiting_queue:
            key = req.cache_request_handle
            if tree_cache.has_uncommitted_restore(req):
                continue
            if self._other_rejected.get(key) is req:
                continue
            if eligible is not None and not eligible(req):
                continue
            if self._capacity_retry_in and key not in previous:
                break
            tokens = (
                tree_cache.prefetch_token_count(req)
                // self.tokens_per_block
                * self.tokens_per_block
            )
            blocks = min(
                tokens // self.tokens_per_block,
                max(0, available - self.swa_slot_bytes) // self.block_bytes,
            )
            if tokens < self.tokens_per_block:
                continue
            if blocks == 0:
                break
            span = blocks * self.tokens_per_block
            nbytes = blocks * self.block_bytes + self.swa_slot_bytes
            selected[key] = _Reservation(req, span, nbytes)
            available -= nbytes
            if span < tokens:
                break
        for key, entry in previous.items():
            if entry.matches(selected.get(key)):
                continue
            if id(entry.req) in waiting and not tree_cache.has_uncommitted_restore(
                entry.req
            ):
                tree_cache.terminate_prefetch(key)
        self._requests = {}
        for key, entry in selected.items():
            old = previous.get(key)
            if entry.matches(old):
                self._requests[key] = old
                continue
            result = tree_cache.prefetch_request(entry.req, max_tokens=entry.tokens)
            if result is False or result is None:
                continue
            ticket = result if type(result) is int else None
            self._requests[key] = _Reservation(
                entry.req, entry.tokens, entry.nbytes, ticket
            )


class EarlyFlexKVPrefetchWindow(FlexKVPrefetchWindow):
    """A-ticket early work with one leader snapshot at formal admission."""

    queued = True

    def __init__(self, *args, **kwargs):
        import threading
        from sglang.srt.environ import envs

        super().__init__(*args, **kwargs)
        self.leader_lock = threading.RLock()
        self.tokenizer_inbox = None
        self.bootstrap_queue = ()
        self.bootstrap_lookahead = max(
            0, envs.SGLANG_FLEXKV_BOOTSTRAP_PREFETCH_LOOKAHEAD.get()
        )
        self._early = {}
        self._deadlines = {}
        self._attempted = {}
        self._ready = {}
        self._local_ready = {}
        self._checkpoint_ready = {}
        self._retired_early = {}
        self._states = {}
        self._wait = {}
        self._wait_started = {}
        self._formal_waiters = False
        self._connector = None

    def attach_tokenizer_inbox(self, inbox, state=None):
        self.tokenizer_inbox = inbox
        self.leader_lock = inbox.lock

    def has_tokenizer_attempt(self, key):
        return key in self._requests or key in self._attempted

    def ready_prefix_end(self, handle, *, local=False):
        return (self._local_ready if local else self._ready).get(handle, 0)

    def local_ready_prefix_end(self, handle, connector):
        return self.ready_prefix_end(handle, local=True)

    def admission_should_wait(self, handle):
        return self._wait.get(handle, False)

    def _charge(self, tokens):
        return tokens // self.tokens_per_block * self.block_bytes + self.swa_slot_bytes

    def _start(
        self,
        req,
        rid,
        tokens,
        namespace,
        connector,
        *,
        early,
        prefix=None,
        tree_cache=None,
    ):
        import time
        from sglang.srt.environ import envs

        key = req.cache_request_handle
        available = max(
            0, self.capacity_bytes - self.reserved_bytes - self.swa_slot_bytes
        )
        span = (
            min(
                len(tokens) // self.tokens_per_block,
                available // self.block_bytes,
            )
            * self.tokens_per_block
        )
        if (
            early
            and span < len(tokens) // self.tokens_per_block * self.tokens_per_block
        ):
            return False
        tokens = tokens[:span]
        nbytes = self._charge(span)
        if (
            not span
            or key in self._requests
            or self._attempted.get(key) is req
            or (key in self._retired_early and self._retired_early[key][0] is req)
            or self._capacity_retry_in
        ):
            return False
        minimum = max(0, envs.SGLANG_FLEXKV_PREFETCH_MIN_LOAD_TOKENS.get())
        local_end = cpu_end = 0
        if tree_cache is not None and hasattr(req, "origin_input_ids"):
            local = getattr(tree_cache, "local_prefix_length", None)
            peek = getattr(tree_cache, "observed_cpu_prefix_end", None)
            local_end = local(req) if local is not None else 0
            cpu_end = (peek(req, local=True) or 0) if peek is not None else 0
            if local_end >= span:
                return False
        if minimum:
            remaining = span - max(local_end, cpu_end)
            estimate = getattr(connector, "queued_prefetch_query_p90", lambda: None)()
            budget = max(0, envs.SGLANG_FLEXKV_PREFETCH_QUERY_BUDGET_MS.get()) / 1000
            if remaining <= 0 or (
                remaining < minimum and (estimate is None or estimate > budget)
            ):
                return False
        ticket = connector.start_prefetch_local(
            rid,
            tokens,
            namespace=namespace,
            prepared_prefix=prefix,
            min_load_tokens=max(0, envs.SGLANG_FLEXKV_PREFETCH_MIN_LOAD_TOKENS.get()),
            bootstrap_query=early,
        )
        if type(ticket) is not int or ticket < 0:
            return False
        self._connector = connector
        self._requests[key] = _Reservation(req, span, nbytes, ticket)
        self._attempted[key] = req
        if early:
            self._early[key] = (rid, tokens, namespace)
            self._deadlines[key] = (
                time.monotonic() + envs.SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S.get()
            )
        return True

    def _has_early_slot(self, *, allow_inflight_metadata=False):
        if len(self._early) >= self.bootstrap_lookahead:
            return False
        return allow_inflight_metadata or all(
            self._states.get(key, {}).get(
                "metadata_done", self._states.get(key, {}).get("terminal", False)
            )
            for key in self._early
        )

    def _update_formal_pressure(self, waiting_queue, tree_cache):
        from sglang.srt.environ import envs

        if self.tokenizer_inbox is not None:
            self.tokenizer_inbox.waiting_queue_len = len(waiting_queue)
        max_reqs = envs.SGLANG_FLEXKV_TOKENIZER_L3_MAX_WAITING_REQS.get()
        max_backlog = envs.SGLANG_FLEXKV_TOKENIZER_L3_MAX_BACKLOG_TOKENS.get()
        overloaded = (max_reqs > 0 and len(waiting_queue) > max_reqs) or any(
            req.cache_request_handle not in self._requests
            and self._attempted.get(req.cache_request_handle) is not req
            for req in waiting_queue[: max(1, self.bootstrap_lookahead)]
        )
        if not overloaded and max_backlog > 0:
            backlog = 0
            peek = getattr(tree_cache, "observed_cpu_prefix_end", None)
            for req in waiting_queue:
                total = len(req.origin_input_ids) + len(req.output_ids)
                hit = req.num_matched_prefix_tokens or 0
                if peek is not None:
                    hit = max(hit, peek(req, local=True) or 0)
                backlog += max(1, total - hit)
                if backlog > max_backlog:
                    overloaded = True
                    break
        self._formal_waiters = overloaded

    def start_tokenizer_jobs(self, candidates, connector):
        if (
            not connector.is_prefetch_leader
            or self._formal_waiters
            or getattr(connector, "has_queued_prefetch_commands", False)
            or getattr(connector, "formal_prefetch_query_backlog", False)
        ):
            return 0
        with self.leader_lock:
            count = 0
            for hint, rid, end, namespace in candidates:
                if len(self._early) >= self.bootstrap_lookahead:
                    break
                tokens = hint.prefix.tokens[:end]
                count += self._start(
                    hint,
                    rid,
                    tokens,
                    namespace,
                    connector,
                    early=True,
                    prefix=hint.prefix,
                )
            return count

    def adopt_tokenizer_job(self, hint, req):
        with self.leader_lock:
            key = req.cache_request_handle
            entry = self._requests.get(key)
            if entry is not None and entry.req is hint:
                self._requests[key] = _Reservation(
                    req, entry.tokens, entry.nbytes, entry.ticket
                )
                self._attempted[key] = req

    def discard_tokenizer_job(self, hint):
        with self.leader_lock:
            key = hint.cache_request_handle
            entry = self._requests.get(key)
            if entry is not None and entry.req is hint:
                self._drop(key, cancel=True)
            retired = self._retired_early.get(key)
            if retired is not None and retired[0] is hint:
                self._retired_early.pop(key, None)
            if self._attempted.get(key) is hint:
                self._attempted.pop(key, None)

    def _drop(self, key, *, cancel=False):
        from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
            _request_key,
        )

        entry = self._requests.get(key)
        if cancel and self._connector is not None and entry is not None:
            self._connector.cancel_prefetch(_request_key(key), ticket=entry.ticket)
        self._requests.pop(key, None)
        self._early.pop(key, None)
        self._deadlines.pop(key, None)
        self._local_ready.pop(key, None)
        self._checkpoint_ready.pop(key, None)
        self._states.pop(key, None)
        self._wait_started.pop(key, None)

    def _observe_local(self, tree_cache=None, *, promoting=()):
        import time
        from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
            _request_key,
        )

        connector = self._connector
        if connector is None:
            return
        connector.poll_prefetch_progress()
        now = time.monotonic()
        for key, (req, deadline, retry) in tuple(self._retired_early.items()):
            if now >= deadline:
                self._retired_early.pop(key, None)
                if self._attempted.get(key) is req:
                    self._attempted.pop(key, None)
        for key, entry in tuple(self._requests.items()):
            if (
                tree_cache is not None
                and hasattr(entry.req, "output_ids")
                and tree_cache.has_uncommitted_restore(entry.req)
            ):
                continue
            snapshot = connector.local_prefetch_snapshot(_request_key(key))
            deadline = self._deadlines.get(key, float("inf"))
            expired = key in self._early and key not in promoting and now >= deadline
            if snapshot is not None and snapshot["ticket"] != entry.ticket:
                self._states.pop(key, None)
                self._local_ready.pop(key, None)
                self._checkpoint_ready.pop(key, None)
                continue
            if snapshot is None:
                previous = self._states.get(key, {})
                self._local_ready.pop(key, None)
                self._checkpoint_ready.pop(key, None)
                running = previous.get("admission_state") == "transport_unknown" or (
                    previous.get("read_started_at") is not None
                    and not previous.get("terminal", False)
                )
                if not running:
                    self._states.pop(key, None)
                if expired and not running:
                    self._retired_early[key] = (entry.req, float("inf"), True)
                    self._drop(key, cancel=True)
                continue
            self._states[key] = snapshot
            checkpoint = max(0, int(snapshot.get("reusable_end", 0)))
            spans = snapshot.get("spans", ())
            self._checkpoint_ready[key] = checkpoint
            self._local_ready[key] = max(
                checkpoint, max((end for begin, end in spans if end > begin), default=0)
            )
            state = snapshot.get("admission_state")
            terminal = snapshot.get("terminal", False)
            protected = bool(
                spans
                or checkpoint
                or state == "transport_unknown"
                or (snapshot.get("read_started_at") is not None and not terminal)
            )
            if protected:
                continue
            rejected = state in ("capacity_rejected", "other_rejected")
            empty = terminal
            if rejected or empty or (expired and not protected):
                if state == "capacity_rejected":
                    self._capacity_retry_in = 4
                    self._attempted.pop(key, None)
                elif key in self._early:
                    failed = rejected or bool(snapshot.get("error")) or expired
                    self._retired_early[key] = (
                        entry.req,
                        float("inf") if failed else deadline,
                        failed,
                    )
                self._drop(key, cancel=True)

    def _promote_waiting_requests(self, waiting_queue):
        for req in waiting_queue:
            key = req.cache_request_handle
            retired = self._retired_early.get(key)
            if retired is not None and retired[0] is req and retired[2]:
                self._retired_early.pop(key, None)
                self._attempted.pop(key, None)
            entry = self._requests.get(key)
            if entry is not None and entry.req is req:
                self._early.pop(key, None)
                self._deadlines.pop(key, None)

    def refresh_local_ready(self, tree_cache, waiting_queue=()):
        if tree_cache.flexkv_connector.is_prefetch_leader:
            with self.leader_lock:
                self._connector = tree_cache.flexkv_connector
                self._observe_local(
                    tree_cache,
                    promoting={req.cache_request_handle for req in waiting_queue},
                )

    def prime_bootstrap(self, waiting_queue, bootstrap_queue, tree_cache):
        connector = tree_cache.flexkv_connector
        if not connector.is_prefetch_leader:
            return
        with self.leader_lock:
            self._connector = connector
            self.bootstrap_queue = bootstrap_queue
            self._observe_local(
                tree_cache,
                promoting={req.cache_request_handle for req in waiting_queue},
            )
            self._promote_waiting_requests(waiting_queue)
            self._update_formal_pressure(waiting_queue, tree_cache)
            needs_formal = any(
                req.cache_request_handle not in self._requests
                and self._attempted.get(req.cache_request_handle) is not req
                for req in waiting_queue
            )
            if needs_formal or self._capacity_retry_in:
                return
            if self.bootstrap_lookahead:
                if (
                    getattr(connector, "has_queued_prefetch_commands", False)
                    or getattr(connector, "formal_prefetch_query_backlog", False)
                    or not self._has_early_slot()
                ):
                    return
                candidates = bootstrap_queue[: self.bootstrap_lookahead]
            else:
                peek = getattr(tree_cache, "observed_cpu_prefix_end", None)
                if waiting_queue or peek is None:
                    return
                candidates = [
                    req for req in bootstrap_queue if peek(req, local=True) is not None
                ]
            for req in candidates:
                query = tree_cache.make_early_cpu_prefix_query(req, self._key(req))
                if query is not None:
                    rid, tokens, namespace = query
                    if (
                        self._start(
                            req,
                            rid,
                            tokens,
                            namespace,
                            connector,
                            early=bool(self.bootstrap_lookahead),
                            tree_cache=tree_cache,
                        )
                        and self.bootstrap_lookahead
                    ):
                        break

    @staticmethod
    def _key(req):
        from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
            _request_key,
        )

        return _request_key(req.cache_request_handle)

    def update(self, waiting_queue, tree_cache, eligible=None, *, observe=True):
        connector = tree_cache.flexkv_connector
        with self.leader_lock:
            self._connector = connector
            if connector.is_prefetch_leader:
                live = {req.cache_request_handle: req for req in waiting_queue}
                if observe:
                    if self._capacity_retry_in:
                        self._capacity_retry_in -= 1
                    self._observe_local(tree_cache, promoting=live)
                self._promote_waiting_requests(waiting_queue)
                self._attempted = {
                    key: req
                    for key, req in self._attempted.items()
                    if live.get(key) is req or key in self._early
                }
                self._retired_early = {
                    key: retired
                    for key, retired in self._retired_early.items()
                    if live.get(key) is retired[0]
                    or any(req is retired[0] for req in self.bootstrap_queue)
                }
                for key, entry in tuple(self._requests.items()):
                    is_req = hasattr(entry.req, "output_ids")
                    if (
                        is_req
                        and (key not in live or live[key] is not entry.req)
                        and all(req is not entry.req for req in self.bootstrap_queue)
                        and not tree_cache.has_uncommitted_restore(entry.req)
                    ):
                        self._drop(key, cancel=True)
                if observe:
                    for req in waiting_queue:
                        if tree_cache.has_uncommitted_restore(req) or (
                            eligible is not None and not eligible(req)
                        ):
                            continue
                        query = tree_cache.make_early_cpu_prefix_query(
                            req, self._key(req)
                        )
                        if query is not None:
                            rid, tokens, namespace = query
                            self._start(
                                req,
                                rid,
                                tokens,
                                namespace,
                                connector,
                                early=False,
                                prefix=getattr(req, "flexkv_tokenizer_prefix", None),
                                tree_cache=tree_cache,
                            )
                self._update_formal_pressure(waiting_queue, tree_cache)
            if not observe:
                connector.sync_early_prefetch({}, retire_only=True)
                return
            import time
            from sglang.srt.environ import envs

            payload = {"entries": {}, "ready": {}, "wait": {}}
            if connector.is_prefetch_leader:
                now = time.monotonic()
                wait_s = (
                    max(0, envs.SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS.get()) / 1000
                )
                for key, entry in self._requests.items():
                    rid = self._key(entry.req)
                    early = self._early.get(key)
                    query = (
                        early
                        if early is not None
                        else tree_cache.make_early_cpu_prefix_query(entry.req, rid)
                    )
                    if query is None:
                        continue
                    _, tokens, namespace = query
                    tokens = tokens[: entry.tokens]
                    payload["entries"][rid] = {
                        "ticket": entry.ticket,
                        "token_ids": tokens,
                        "namespace": namespace,
                        "candidate_start_token": 0,
                        "nbytes": entry.nbytes,
                        "tokens": entry.tokens,
                    }
                    payload["ready"][rid] = self._checkpoint_ready.get(key, 0)
                    state = self._states.get(key, {})
                    read_started = state.get("read_started_at")
                    estimate = getattr(
                        connector, "queued_prefetch_read_p90", lambda: None
                    )()
                    should_wait = False
                    if (
                        wait_s > 0
                        and read_started is not None
                        and estimate is not None
                        and state.get("read_complete", False)
                        and not state.get("terminal", False)
                    ):
                        from sglang.srt.runtime_context import get_schedule

                        benefit = max(0, state.get("benefit_tokens", 0))
                        budget = min(
                            wait_s, benefit / get_schedule().prefill_ttft_throughput
                        )
                        started = self._wait_started.setdefault(key, now)
                        ready_at = read_started + estimate
                        should_wait = now <= ready_at <= started + budget
                    payload["wait"][rid] = should_wait
            payload = connector.sync_early_prefetch(payload)
            by_rid = {self._key(req): req for req in waiting_queue}
            self._ready = {
                req.cache_request_handle: payload["ready"].get(rid, 0)
                for rid, req in by_rid.items()
            }
            self._wait = {
                req.cache_request_handle: payload["wait"].get(rid, False)
                for rid, req in by_rid.items()
            }
            if not connector.is_prefetch_leader:
                self._requests = {
                    by_rid[rid].cache_request_handle: _Reservation(
                        by_rid[rid], entry["tokens"], entry["nbytes"], entry["ticket"]
                    )
                    for rid, entry in payload["entries"].items()
                    if rid in by_rid
                }

    def reset(self):
        with self.leader_lock:
            super().reset()
            self._early.clear()
            self._deadlines.clear()
            self._attempted.clear()
            self._ready.clear()
            self._local_ready.clear()
            self._checkpoint_ready.clear()
            self._retired_early.clear()
            self._states.clear()
            self._wait.clear()
            self._wait_started.clear()
            self.bootstrap_queue = ()
            self._formal_waiters = False
