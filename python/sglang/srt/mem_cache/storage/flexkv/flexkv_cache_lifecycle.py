"""Shared request identity, restore ownership, and prefetch lifecycle for FlexKV.

Tree insertion, SWA allocation, and store node locking stay in the adapters.
This mixin owns only the protocol shared by ordinary and hybrid caches.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from array import array
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.radix_cache import RadixKey

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


class _FlexKVProfiler:
    """Aggregate scheduler-thread FlexKV costs and dump per time window.

    Every stage here runs on the scheduler thread while a forward is in
    flight, so the window total (not the per-call mean) is the throughput
    that the device cannot get back. Totals are reported per window and
    reset, so a window can be attributed to one benchmark phase instead of
    being diluted by warmup.
    """

    __slots__ = ("_lock", "_ms", "_gauge", "_last", "_interval", "enabled")

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # name -> [calls, total_ms, max_ms]; only these sum into blocked_tot.
        self._ms: dict[str, list[float]] = {}
        # name -> [count, total_value]; event counters and sizes.
        self._gauge: dict[str, list[float]] = {}
        self._last = time.perf_counter()
        self._interval = float(os.environ.get("SGLANG_FLEXKV_PROF_INTERVAL_S", "5"))
        # Off unless asked for: these stages run on the scheduler thread, so
        # leaving them on by default would tax every deployment and would
        # silently sit inside any FlexKV-vs-baseline comparison.
        self.enabled = _env_flag("SGLANG_FLEXKV_PROF", False)

    def add_ms(self, name: str, ms: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            entry = self._ms.get(name)
            if entry is None:
                self._ms[name] = [1.0, ms, ms]
            else:
                entry[0] += 1.0
                entry[1] += ms
                if ms > entry[2]:
                    entry[2] = ms

    def count(self, name: str, n: int = 1) -> None:
        """Record an event occurrence; never counted as blocked time."""
        if not self.enabled:
            return
        with self._lock:
            entry = self._gauge.get(name)
            if entry is None:
                self._gauge[name] = [float(n), 0.0]
            else:
                entry[0] += n

    def gauge(self, name: str, value: float) -> None:
        """Record a non-time quantity (tokens, batch size) for averaging."""
        if not self.enabled:
            return
        with self._lock:
            entry = self._gauge.get(name)
            if entry is None:
                self._gauge[name] = [1.0, value]
            else:
                entry[0] += 1.0
                entry[1] += value

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        begin = time.perf_counter_ns()
        try:
            yield
        finally:
            self.add_ms(name, (time.perf_counter_ns() - begin) / 1e6)

    def maybe_dump(self) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        if now - self._last < self._interval:
            return
        with self._lock:
            ms, self._ms = self._ms, {}
            gauge, self._gauge = self._gauge, {}
            window = now - self._last
            self._last = now
        if not ms and not gauge:
            return
        # E0 brackets E1-E3, so counting it would double count the hook.
        total = sum(v[1] for name, v in ms.items() if not name.startswith("E0."))
        parts = " ".join(
            "{}(n={:.0f},tot={:.1f},avg={:.3f},max={:.2f})".format(
                name, v[0], v[1], v[1] / v[0] if v[0] else 0.0, v[2]
            )
            for name, v in sorted(ms.items(), key=lambda kv: -kv[1][1])
        )
        gauges = " ".join(
            (
                "{}(n={:.0f},avg={:.1f})".format(
                    name, v[0], v[1] / v[0] if v[0] else 0.0
                )
                if v[1]
                else "{}(n={:.0f})".format(name, v[0])
            )
            for name, v in sorted(gauge.items())
        )
        logger.info(
            "[FlexKV-Prof] window=%.2fs blocked_tot=%.1fms (%.1f%% of window) %s | %s",
            window,
            total,
            100.0 * total / (window * 1e3) if window > 0 else 0.0,
            parts,
            gauges,
        )


PROF = _FlexKVProfiler()

# Diagnostic A/B switches. Each one removes a candidate cost without
# changing any other behaviour, so a paired run attributes the gap
# directly. All default to off.
SKIP_PREFETCH = _env_flag("SGLANG_FLEXKV_SKIP_PREFETCH")
SKIP_STORE = _env_flag("SGLANG_FLEXKV_SKIP_STORE")
SKIP_STORE_VALIDATE = _env_flag("SGLANG_FLEXKV_SKIP_STORE_VALIDATE")


def _request_key(handle: CacheRequestHandle) -> str:
    """Keep attempt identity in FlexKV's string tracking keys."""
    return json.dumps([handle.rid, handle.attempt_id], separators=(",", ":"))


def _namespace_kwargs(connector, extra_key, cache_salt) -> Optional[dict]:
    """Return scoped connector arguments, or None when reuse is unsupported.

    A single JSON component distinguishes null, empty strings and embedded
    separators without depending on FlexKV's namespace component delimiter.
    Unscoped requests keep their historical hash and connector call signature.
    """
    if extra_key is None and cache_salt is None:
        return {}
    if getattr(connector, "supports_cache_namespace", False) is not True:
        return None
    return {
        "namespace": [
            json.dumps(
                ["sglang-cache-v1", extra_key, cache_salt], separators=(",", ":")
            )
        ]
    }


def _immutable_key_tokens(raw, is_bigram=False):
    from flexkv.common.block import as_immutable_int64_tokens

    if not is_bigram:
        return as_immutable_int64_tokens(raw)
    values = np.asarray(raw, dtype=np.int64)
    if values.ndim != 1:
        raise ValueError("FlexKV token IDs must be one-dimensional")
    if (values < 0).any() or (values >= 2**31).any():
        raise ValueError("FlexKV bigram token IDs must fit nonnegative int31")
    packed = np.empty(max(0, len(values) - 1), dtype=np.int64)
    np.left_shift(values[:-1], 32, out=packed)
    np.bitwise_or(packed, values[1:], out=packed)
    packed.setflags(write=False)
    return packed


@dataclass
class _RestoreLease:
    """Fresh destination slots retained until cache commit or a fenced reset."""

    generation: int
    rid: str
    req: Req
    device_indices: torch.Tensor


class FlexKVCacheLifecycleMixin:
    flexkv_prefetch_window = None
    cpu_prefix_probe = None

    def _configure_prefetch_window(self):
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_disagg, get_parallel
        from sglang.srt.managers.flexkv_cpu_prefix_probe import FlexKVCpuPrefixProbe
        from sglang.srt.managers.flexkv_prefetch_window import (
            EarlyFlexKVPrefetchWindow,
            FlexKVPrefetchWindow,
        )

        self.flexkv_prefetch_window = None
        self.cpu_prefix_probe = None
        connector = self.flexkv_connector
        early = envs.SGLANG_FLEXKV_ASYNC_PREFETCH.get()
        peek = envs.SGLANG_FLEXKV_EARLY_CPU_PEEK.get()
        if not (early or peek or _env_flag("SGLANG_FLEXKV_BYTE_PREFETCH_WINDOW")):
            return
        prefill = get_disagg().disaggregation_mode == "prefill"
        pp1 = get_parallel().pp_size == 1
        if prefill and pp1 and (early or peek):
            if get_parallel().dp_size != 1:
                raise ValueError("FlexKV early prefetch requires DP=1 and PP=1")
            supported = connector.sync_cpu_prefix_probe(
                {"supported": getattr(connector, "supports_cpu_prefix_probe", False)}
            )
            if not supported["supported"]:
                if early:
                    raise RuntimeError(
                        "FlexKV early prefetch requires paired SDK prefix probes"
                    )
                if connector.is_prefetch_leader:
                    logger.warning(
                        "Optional FlexKV early CPU peek disabled: unsupported runtime"
                    )
                peek = False
            if peek:
                self.cpu_prefix_probe = FlexKVCpuPrefixProbe(
                    connector,
                    envs.SGLANG_FLEXKV_EARLY_CPU_PEEK_BATCH.get(),
                    envs.SGLANG_FLEXKV_EARLY_CPU_PEEK_TOKENS.get(),
                    envs.SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S.get(),
                )
        if not (early or _env_flag("SGLANG_FLEXKV_BYTE_PREFETCH_WINDOW")):
            return
        if (
            not prefill
            or not pp1
            or not getattr(connector, "_prefetch_enabled", False)
            or not getattr(connector, "_chunked_prefetch", False)
        ):
            return
        if not getattr(connector, "_admission_observation", False):
            raise RuntimeError(
                "Byte prefetch window requires paired SDK admission observation"
            )
        window_type = EarlyFlexKVPrefetchWindow if early else FlexKVPrefetchWindow
        self.flexkv_prefetch_window = window_type.from_connector(connector)

    def prefetch_token_count(self, req):
        fill_ids = req.full_untruncated_fill_ids
        count = min(
            req._compute_max_prefix_len(len(fill_ids)),
            max(0, len(fill_ids) - self.swa_reprefill_tail_tokens()),
        ) if fill_ids else 0
        count -= int(bool(getattr(self, "is_eagle", False)))
        return max(0, count) // self.page_size * self.page_size

    def observe_prefetch_admissions(self, handles):
        keys = {_request_key(handle): handle for handle in handles}
        result = self.flexkv_connector.observe_prefetch_admissions(tuple(keys))
        return {keys[rid]: snapshot for rid, snapshot in result.items() if rid in keys}

    def _request_token_snapshot(self, req, end, is_bigram=False):
        """Cache owned tokens while immutable input and append-only output are unchanged."""
        origin, output = req.origin_input_ids, req.output_ids
        prefix = getattr(req, "flexkv_tokenizer_prefix", None)
        source = getattr(req, "flexkv_tokenizer_prefix_source", None)
        if (
            not output
            and prefix is not None
            and source is not None
            and source[0] is origin
            and source[1:] == (len(origin), req.extra_key, req.cache_salt, is_bigram)
            and len(prefix.tokens) >= end
            and prefix.tokens.dtype == np.int64
            and prefix.tokens.ndim == 1
            and prefix.tokens.flags.c_contiguous
            and not prefix.tokens.flags.writeable
        ):
            tokens = prefix.tokens
            return tokens if len(tokens) == end else tokens[:end]
        shape = (len(origin), len(output), is_bigram)
        snapshot = getattr(req, "_flexkv_token_snapshot", None)
        if (
            snapshot is None
            or snapshot[0] is not origin
            or snapshot[1] is not output
            or snapshot[2] != shape
        ):
            if output:
                raw = np.empty(len(origin) + len(output), dtype=np.int64)
                raw[: len(origin)] = origin
                raw[len(origin) :] = output
                raw.setflags(write=False)
            else:
                raw = origin
            snapshot = (origin, output, shape, _immutable_key_tokens(raw, is_bigram))
            req._flexkv_token_snapshot = snapshot
        tokens = snapshot[3]
        return tokens if len(tokens) == end else tokens[:end]

    def _match_token_snapshot(self, req, key):
        source = key.token_ids
        origin = getattr(req, "origin_input_ids", None)
        if origin is not None and (
            (source is origin and not req.output_ids)
            or (
                source is getattr(req, "full_untruncated_fill_ids", None)
                and not req.is_dllm()
                and len(source) == len(origin) + len(req.output_ids)
            )
        ):
            return self._request_token_snapshot(req, len(key), key.is_bigram)
        raw = np.asarray(source)[: key._raw_len()]
        return _immutable_key_tokens(raw, key.is_bigram)

    def make_tokenizer_prefix_query(self, ids, extra_key, cache_salt, limit, rid):
        limit = min(limit, max(0, len(ids) - self.swa_reprefill_tail_tokens()))
        key = RadixKey(
            ids,
            extra_key,
            is_bigram=bool(getattr(self, "is_eagle", False)),
            limit=limit,
            cache_salt=cache_salt,
        ).page_aligned_view(self.page_size)
        namespace = _namespace_kwargs(self.flexkv_connector, extra_key, cache_salt)
        if not key or namespace is None:
            return None
        raw = np.asarray(ids)[: key._raw_len()]
        return rid, _immutable_key_tokens(raw, key.is_bigram), namespace.get("namespace")

    def make_early_cpu_prefix_query(self, req, rid):
        if (
            self.disable
            or req.session is not None
            or req.output_ids
            or req.positional_embed_overrides is not None
            or req.is_dllm()
        ):
            return None
        total = len(req.origin_input_ids)
        limit = min(
            req._compute_max_prefix_len(total),
            max(0, total - self.swa_reprefill_tail_tokens()),
        )
        eagle = bool(getattr(self, "is_eagle", False))
        end = max(0, limit - int(eagle)) // self.page_size * self.page_size
        namespace = _namespace_kwargs(self.flexkv_connector, req.extra_key, req.cache_salt)
        if not end or namespace is None:
            return None
        return rid, self._request_token_snapshot(req, end, eagle), namespace.get("namespace")

    def waiting_l1_probe_version(self):
        return None

    def _observed_waiting_device_prefix(self, req, limit, reprefill_tail):
        if req.output_ids:
            return None
        version_fn = getattr(self, "waiting_l1_probe_version", None)
        version = version_fn() if callable(version_fn) else None
        sort_probe = getattr(req, "waiting_device_readonly_prefix_probe", None)
        if (
            isinstance(version, int)
            and sort_probe is not None
            and sort_probe[0] is self
            and sort_probe[1] == version
            and sort_probe[2] == len(req.origin_input_ids)
            and sort_probe[3] == reprefill_tail
            and sort_probe[4] == req.extra_key
            and sort_probe[5] == (req.cache_salt or None)
            and getattr(req, "waiting_device_readonly_prefix_probe_limit", len(req.origin_input_ids)) >= limit
        ):
            return min(limit, sort_probe[6])
        metric_probe = getattr(req, "_waiting_l1_prefix_probe", None)
        if (
            metric_probe is not None and metric_probe[0] == 0
            and getattr(req, "_waiting_l1_prefix_probe_limit", len(req.origin_input_ids)) >= limit
        ):
            if isinstance(version, int):
                if getattr(req, "_waiting_l1_prefix_probe_version", None) == (self, version):
                    return min(limit, metric_probe[1])
            elif time.monotonic() - metric_probe[2] < 0.5:
                return min(limit, metric_probe[1])
        return None

    def local_prefix_length(self, req, *, ready_tokens=0):
        total = len(req.origin_input_ids) + len(req.output_ids)
        limit = req._compute_max_prefix_len(total)
        if self.disable or req.positional_embed_overrides is not None:
            return 0
        if self.has_uncommitted_restore(req):
            return min(req.prefix_len, limit)
        ids = req.origin_input_ids
        if req.output_ids:
            ids = ids + req.output_ids
        tail = getattr(self, "swa_reprefill_tail_tokens", None)
        reprefill_tail = tail() if tail is not None else 0
        limit = min(limit, max(0, total - reprefill_tail))
        inner = getattr(self, "_inner_cache", None)
        core = getattr(inner, "tree_core", None)
        eagle = getattr(core, "is_eagle", getattr(self, "is_eagle", False))
        probe_limit = max(0, limit - int(bool(eagle)))
        probe_limit = probe_limit // self.page_size * self.page_size
        observed = self._observed_waiting_device_prefix(req, probe_limit, reprefill_tail)
        if observed is not None:
            return min(probe_limit, max(observed, ready_tokens))
        key = RadixKey(ids, req.extra_key, limit=limit, cache_salt=req.cache_salt)
        key, _ = key.maybe_to_bigram_view(bool(eagle))
        key = key.page_aligned_view(self.page_size)
        reusable = self.match_prefix_len_readonly(key)
        version = self.waiting_l1_probe_version()
        if not req.output_ids:
            req._waiting_l1_prefix_probe = (0, reusable, time.monotonic())
            req._waiting_l1_prefix_probe_limit = len(key)
            req._waiting_l1_prefix_probe_version = (
                (self, version) if isinstance(version, int) else None
            )
        if not req.output_ids and isinstance(version, int):
            req.waiting_device_readonly_prefix_probe = (
                self,
                version,
                len(req.origin_input_ids),
                tail() if tail is not None else 0,
                req.extra_key,
                req.cache_salt or None,
                min(len(key), reusable),
            )
            req.waiting_device_readonly_prefix_probe_limit = len(key)
        return min(len(key), max(reusable, ready_tokens))

    def swa_reprefill_tail_tokens(self, req=None):
        return 0

    def advance_cpu_prefix_probe(self, requests):
        if self.cpu_prefix_probe is None:
            return False
        return self.cpu_prefix_probe.advance(
            requests, self.make_early_cpu_prefix_query, _request_key
        )

    def observed_cpu_prefix_end(self, req, query_end=None, *, local=False):
        from sglang.srt.environ import envs

        if (
            self.cpu_prefix_probe is None
            or req.output_ids
            or req.session is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or envs.SGLANG_RADIX_FORCE_MISS.get()
        ):
            return None
        return self.cpu_prefix_probe.prefix_end(
            _request_key(req.cache_request_handle), query_end, local=local
        )

    def observed_ready_prefetch_end(self, req, *, local=False):
        from sglang.srt.environ import envs

        if (
            self.disable
            or req.output_ids
            or req.session is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or envs.SGLANG_RADIX_FORCE_MISS.get()
        ):
            return None
        rid = _request_key(req.cache_request_handle)
        connector = self.flexkv_connector
        spans = getattr(connector, "_prefetch_loaded_spans", {}).get(rid, ())
        best = max((end for _, end in spans), default=0)
        peek = getattr(connector, "peek_prefetch_attribution", None)
        if local and callable(peek):
            _, spans = peek(rid)
            best = max(best, max((end for _, end in spans), default=0))
        window = self.flexkv_prefetch_window
        if (
            window is not None
            and getattr(window, "queued", False)
            and not getattr(req, "bypass_local_cache", False)
        ):
            best = max(
                best, window.ready_prefix_end(req.cache_request_handle, local=local) or 0
            )
        return best or None

    def observed_l3_prefix_end(self, req, *, local=False):
        from sglang.srt.environ import envs

        if (
            self.disable
            or req.output_ids
            or req.session is not None
            or getattr(req, "positional_embed_overrides", None) is not None
            or envs.SGLANG_RADIX_FORCE_MISS.get()
        ):
            return None
        rid = _request_key(req.cache_request_handle)
        connector = self.flexkv_connector
        observe = getattr(connector, "observed_l3_prefix_end", None)
        spans = getattr(connector, "_prefetch_loaded_spans", {}).get(rid, ())
        return max(
            (observe(rid) or 0)
            if callable(observe) and not getattr(req, "bypass_local_cache", False)
            else 0,
            max((end for _, end in spans), default=0),
            self.observed_ready_prefetch_end(req, local=local) or 0,
        )

    def has_staged_prefetch(self, handle, req=None):
        if req is not None and req.storage_hit_length > 0:
            return True
        rid = _request_key(handle)
        return self.flexkv_connector._prefetch_loaded_tokens.get(rid, 0) > 0

    def _init_restore_state(self) -> None:
        self._restore_leases: dict[str, _RestoreLease] = {}
        self._aborted_restore_leases: dict[int, _RestoreLease] = {}
        self._restore_generation = 0

    def _register_restore_lease(self, req: Req, slots: torch.Tensor) -> _RestoreLease:
        rid = _request_key(req.cache_request_handle)
        if rid in self._restore_leases:
            raise RuntimeError(f"FlexKV duplicate load-back: rid={rid}")
        lease = _RestoreLease(
            generation=self._restore_generation, rid=rid, req=req, device_indices=slots
        )
        self._restore_generation += 1
        self._restore_leases[rid] = lease
        req.pending_restore_generation = lease.generation
        req.pending_restore_slots = slots
        return lease

    def has_uncommitted_restore(self, req: Req) -> bool:
        return _request_key(req.cache_request_handle) in self._restore_leases

    def _release_load_marker(self, handle: CacheRequestHandle) -> None:
        # A held lookup pins its matched host prefix until init_load_back or an
        # explicit release. The connector only cancels it when a later lookup
        # for the same rid hits, so rematch and completion release it here.
        rid = _request_key(handle)
        if self._load_markers.pop(rid, None) is not None:
            self.flexkv_connector.release_pending(rid)

    @staticmethod
    def _restore_lease_matches_req(req: Req, lease: _RestoreLease) -> bool:
        return (
            lease.req is req
            and getattr(req, "pending_restore_generation", None) == lease.generation
            and getattr(req, "pending_restore_slots", None) is lease.device_indices
        )

    def _validate_restore_lease(self, req: Req) -> Optional[_RestoreLease]:
        lease = self._restore_leases.get(_request_key(req.cache_request_handle))
        if lease is None or lease.req is not req:
            # An older aborted Req may finish after a new Req reused its rid.
            # Find by object identity, never commit the successor's lease.
            lease = next(
                (
                    item
                    for item in self._aborted_restore_leases.values()
                    if item.req is req
                ),
                lease,
            )
        if lease is not None and not self._restore_lease_matches_req(req, lease):
            # Ordinary completion mutates/frees KV. Continuing on a mismatch
            # could free a different owner's slots and free them again at reset.
            raise RuntimeError(
                f"FlexKV restore lease mismatch: rid={_request_key(req.cache_request_handle)}"
            )
        return lease

    def _forget_restore_lease(self, lease: _RestoreLease) -> None:
        if self._restore_leases.get(lease.rid) is lease:
            self._restore_leases.pop(lease.rid)
        if self._aborted_restore_leases.get(lease.generation) is lease:
            self._aborted_restore_leases.pop(lease.generation)
        # Reset trusts the allocation ledger, not mutable request fields. Do
        # not overwrite fields belonging to another generation of the Req.
        if self._restore_lease_matches_req(lease.req, lease):
            lease.req.pending_restore_generation = None
            lease.req.pending_restore_slots = None
            lease.req._flexkv_uncached_restore = False

    def _commit_restore(self, req: Req) -> None:
        lease = self._validate_restore_lease(req)
        if lease is not None:
            self._forget_restore_lease(lease)
        else:
            req._flexkv_uncached_restore = False

    def _free_uncommitted_restores(self) -> None:
        # Only call after connector.reset has fenced all DMA. Request metadata
        # may be stale; each ledger entry still identifies the allocation to free.
        failed = []
        leases = list(self._restore_leases.values()) + list(
            self._aborted_restore_leases.values()
        )
        for lease in leases:
            try:
                self.token_to_kv_pool_allocator.free(lease.device_indices)
            except Exception:
                logger.exception(
                    "FlexKV failed to free restore slots rid=%s", lease.rid
                )
                failed.append(lease.rid)
                continue
            self._forget_restore_lease(lease)
        if failed:
            # Attempt every allocation, retain failures for diagnosis/retry, and
            # do not report a successful reset or discard the remaining ledger.
            raise RuntimeError(f"FlexKV failed to free restore allocations: {failed}")

    def prefetch_request(self, req: Req, *, max_tokens=None):
        """Start queued prefetch when device (L1) does not already cover the prefix.

        Only SGLang's GPU radix is probed here: FlexKV prefetch cannot see L1
        (``ignore_gpu``). A full L1 hit skips FlexKV entirely. Otherwise one
        ``prefetch_async`` jointly matches L2+Mooncake; L2-only hits produce no
        REMOTE transfer. L2→L1 H2D stays on the admission ``lookup_kv`` path.
        """
        if SKIP_PREFETCH:
            PROF.count("D.prefetch_skipped_by_env")
            return False
        # Do not call match_prefix with req= here: that path may plan host work.
        with PROF.stage("D1.init_next_round_input"):
            req.init_next_round_input(tree_cache=None, cow_mamba=False)
        fill_ids = req.full_untruncated_fill_ids
        if not fill_ids:
            return False
        reprefill_tail = self.swa_reprefill_tail_tokens()
        match_end = min(
            req._compute_max_prefix_len(len(fill_ids)),
            max(0, len(fill_ids) - reprefill_tail),
        )
        key = RadixKey(
            fill_ids, req.extra_key,
            is_bigram=bool(getattr(self, "is_eagle", False)),
            limit=match_end, cache_salt=req.cache_salt,
        )
        if max_tokens is not None:
            count = max(0, min(len(key), max_tokens))
            key = RadixKey(
                key.token_ids, key.extra_key, is_bigram=key.is_bigram,
                limit=count + int(key.is_bigram and count > 0), cache_salt=key.cache_salt,
            )
        key = key.page_aligned_view(self.page_size)
        aligned_len = len(key)
        if aligned_len <= 0:
            return False
        with PROF.stage("D3.l1_probe_match_prefix"):
            observed = self._observed_waiting_device_prefix(
                req, aligned_len, reprefill_tail
            )
            if observed is not None:
                device_len = observed
            else:
                device_len = int(self.match_prefix_len_readonly(key))
                if not req.output_ids:
                    req._waiting_l1_prefix_probe = (
                        0, device_len, time.monotonic()
                    )
                    req._waiting_l1_prefix_probe_limit = aligned_len
                    version = self.waiting_l1_probe_version()
                    req._waiting_l1_prefix_probe_version = (
                        (self, version) if isinstance(version, int) else None
                    )
        if device_len >= aligned_len:
            PROF.count("D.prefetch_skipped_device_hit")
            logger.info(
                "[FlexKV] skip prefetch: device hit rid=%s tokens=%d",
                req.rid,
                device_len,
            )
            return False

        # How much of the prefix this prefetch could possibly win. A tail-only
        # candidate (share=0) can never be served by L2/L3 because those tokens
        # have never been stored by anyone.
        PROF.count("D.prefetch_issued")
        PROF.gauge("D.candidate_tokens", float(aligned_len - device_len))
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, req.extra_key, req.cache_salt
        )
        if namespace_kwargs is not None:
            with PROF.stage("D2.token_buffer"):
                raw = self._match_token_snapshot(req, key)
            with PROF.stage("D4.prefetch_async"):
                ticket = self._prefetch_full_tokens(
                    req.cache_request_handle, raw, device_len, namespace_kwargs
                )
                return ticket if isinstance(ticket, int) and ticket >= 0 else False
        return False

    def prefetch_from_storage(
        self,
        handle: CacheRequestHandle,
        last_host_node=None,
        token_ids=None,
        last_hash=None,
        prefix_keys=None,
        *,
        matched_prefix_tokens=None,
        extra_key=None,
        cache_salt=None,
    ) -> None:
        """Pass the complete token hash chain and the candidate's absolute offset."""
        del last_host_node, last_hash, prefix_keys
        if SKIP_PREFETCH:
            PROF.count("D.prefetch_skipped_by_env")
            return
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, extra_key, cache_salt
        )
        if namespace_kwargs is None or token_ids is None or len(token_ids) == 0:
            return
        prefix_len = 0 if matched_prefix_tokens is None else len(matched_prefix_tokens)
        ids = array("q", () if matched_prefix_tokens is None else matched_prefix_tokens)
        ids.extend(token_ids)
        aligned_len = len(ids) // self.page_size * self.page_size
        if aligned_len < len(ids):
            del ids[aligned_len:]
        if len(ids) <= prefix_len:
            return
        self._prefetch_full_tokens(handle, ids, prefix_len, namespace_kwargs)

    def _prefetch_full_tokens(
        self,
        handle: CacheRequestHandle,
        ids: array,
        candidate_start: int,
        namespace_kwargs: dict,
    ):
        # candidate_start is the L1 prefix: chunked prefetch skips it, and an
        # L2-only connector issues the admission lookup (same mask) early.
        return self.flexkv_connector.prefetch_async(
            _request_key(handle),
            ids,
            sglang_req_id=handle.rid,
            candidate_start_token=candidate_start,
            **namespace_kwargs,
        )

    def check_prefetch_progress(self, handle: CacheRequestHandle) -> bool:
        rid = _request_key(handle)
        # Called from the waiting-queue loop, so it can run many times per
        # admitted request; the window total matters more than the mean.
        with PROF.stage("D5.check_prefetch_progress"):
            done = self.flexkv_connector.check_prefetch_progress(rid)
        return done

    def should_wait_for_prefetch(self, req, schedule_time) -> bool:
        from sglang.srt.environ import envs
        from sglang.srt.runtime_context import get_schedule

        window = self.flexkv_prefetch_window
        if window is None or not window.admission_should_wait(req.cache_request_handle):
            return False
        target = get_schedule().prefill_ttft_target_s
        arrival = req.time_stats.prefill_ttft_arrival_time
        wait_s = max(0, envs.SGLANG_FLEXKV_PREFETCH_ADMISSION_WAIT_MS.get()) / 1000
        return (
            target is None or not arrival or schedule_time - arrival + wait_s < target
        )

    def drive_storage_prefetch(self) -> None:
        """Advance prefetch readiness outside batch creation (best effort).

        check_prefetch_progress only runs while a batch is being built, so when
        the scheduler yields to prefetch it stops collecting the very verdicts
        it is waiting for. Calling this from the event loop decouples the two.
        Self-throttled and collective-free on the FlexKV side, so it is safe to
        call on every pass.
        """
        drive = getattr(self.flexkv_connector, "poll_prefetch_progress", None)
        if drive is not None:
            with PROF.stage("D6.drive_storage_prefetch"):
                drive()

    def terminate_prefetch(self, handle: CacheRequestHandle) -> None:
        rid = _request_key(handle)
        self.flexkv_connector.cancel_prefetch(rid)

    def peek_prefetch_loaded_span(self, handle):
        return self.flexkv_connector.peek_prefetch_loaded_span(_request_key(handle))

    def pop_prefetch_loaded_span(
        self, handle: CacheRequestHandle
    ) -> tuple[int, Optional[int]]:
        rid = _request_key(handle)
        if getattr(self.flexkv_connector, "_chunked_prefetch", False):
            return self.flexkv_connector.pop_prefetch_loaded_span(rid)
        return self.pop_prefetch_loaded_tokens(handle), None

    def pop_prefetch_loaded_tokens(self, handle: CacheRequestHandle) -> int:
        rid = _request_key(handle)
        pop = getattr(self.flexkv_connector, "pop_prefetch_loaded_tokens", None)
        if callable(pop):
            return int(pop(rid))
        # Older FlexKV builds do not track the materialized REMOTE2H prefix.
        # Reporting 0 attributes the whole hit to the host tier, which only
        # skews the #cached-host / #cached-storage split in the logs.
        del rid
        return 0
