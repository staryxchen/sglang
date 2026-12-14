"""Bounded, one-way tokenizer hints for a local Python Prefill cache leader."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from array import array
from concurrent.futures import Future
from dataclasses import dataclass

import zmq

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_memory, get_parallel

logger = logging.getLogger(__name__)
_MAX_HEADER_BYTES = 16384
_MAX_KEY_BYTES = 4096


def _env_value(name, default):
    value = getattr(envs, name, None)
    return value.get() if value is not None else default


def tokenizer_prefetch_capacity() -> int:
    capacity = _env_value("SGLANG_FLEXKV_TOKENIZER_PREFETCH_CAPACITY", 64)
    if "SGLANG_FLEXKV_TOKENIZER_PREFETCH_CAPACITY" not in os.environ:
        capacity = max(
            capacity, _env_value("SGLANG_FLEXKV_BOOTSTRAP_PREFETCH_LOOKAHEAD", 4)
        )
    return min(4096, max(1, capacity))


def tokenizer_prefetch_endpoint(port_args):
    endpoint = port_args.scheduler_input_ipc_name
    if (
        not _env_value("SGLANG_FLEXKV_TOKENIZER_PREFETCH", True)
        or not (
            _env_value("SGLANG_FLEXKV_ASYNC_PREFETCH", False)
            or _env_value("SGLANG_FLEXKV_EARLY_CPU_PEEK", False)
        )
        or _env_value("SGLANG_RUST_SERVER", False)
        or _env_value("SGLANG_TEST_SCRIPTED_RUNTIME", False)
        or get_disagg().disaggregation_mode != "prefill"
        or not (
            get_memory().enable_flexkv or get_memory().radix_cache_backend == "flexkv"
        )
        or get_parallel().dp_size != 1
        or get_parallel().pp_size != 1
        or not isinstance(endpoint, str)
        or not endpoint.startswith("ipc://")
    ):
        return None
    return endpoint + ".flexkv"


def _prefix_limit(length, limit, tail_tokens):
    return max(0, min(limit, length - max(0, tail_tokens)))


def _valid_ticket(ticket):
    return (
        isinstance(ticket, (list, tuple))
        and len(ticket) == 2
        and all(type(value) is int and 0 < value < 2**63 for value in ticket)
    )


def _valid_key(value, *, optional=False):
    return (optional and value is None) or (
        isinstance(value, str)
        and (optional or bool(value))
        and len(value.encode("utf-8")) <= _MAX_KEY_BYTES
    )


def _same_token_ids(ids, expected):
    if isinstance(ids, array):
        return ids == expected
    if not isinstance(ids, (list, tuple)) or len(ids) != len(expected):
        return False
    return all(
        type(token) is int and token == other for token, other in zip(ids, expected)
    )


class TokenizerPrefetchSender:
    def __init__(self, endpoint, limit):
        self.socket = zmq.Context.instance().socket(zmq.PUSH)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.SNDHWM, max(1, limit))
        self.socket.setsockopt(zmq.IMMEDIATE, 1)
        self.socket.connect(endpoint)
        self.pid = os.getpid()
        self.last_stamp = 0

    def close(self):
        self.socket.close(linger=0)

    def offer(self, req, processor):
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.managers.schedule_batch import max_cacheable_prefix_len

        if not isinstance(req, TokenizedGenerateReqInput):
            return False
        req.flexkv_tokenizer_ticket = None
        if (
            not req.input_ids
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
            or req.session_id is not None
            or req.session_params is not None
            or (req.need_wait_for_mm_inputs and req.mm_inputs is None)
            or any(
                getattr(req.sampling_params, name, None) is not None
                for name in ("json_schema", "regex", "ebnf", "structural_tag")
            )
            or not self.socket.getsockopt(zmq.EVENTS) & zmq.POLLOUT
        ):
            return False
        ids = req.input_ids
        if not isinstance(ids, (array, list, tuple)):
            return False
        if not isinstance(ids, array) or ids.typecode != "q":
            try:
                ids = array("q", ids)
            except (TypeError, ValueError, OverflowError):
                return False
        mm = req.mm_inputs
        if mm is not None:
            if not getattr(processor, "supports_flexkv_offset_padding", False):
                return False
            if not mm.mm_items:
                return False
            from sglang.srt.managers.schedule_batch import Modality

            token_ids = {
                Modality.IMAGE: getattr(mm, "im_token_id", None),
                Modality.AUDIO: getattr(mm, "audio_token_id", None),
                Modality.VIDEO: getattr(mm, "video_token_id", None),
            }
            for item in mm.mm_items:
                if (
                    token_ids.get(item.modality) is None
                    or type(item.pad_value) is not int
                    or not -(2**63) <= item.pad_value < 2**63
                    or not item.offsets
                    or any(
                        len(offset) != 2
                        or any(type(value) is not int for value in offset)
                        or not 0 <= offset[0] <= offset[1] < len(ids)
                        for offset in item.offsets
                    )
                ):
                    return False
            from sglang.srt.managers.mm_utils import (
                MultiModalityDataPaddingPatternMultimodalTokens,
            )

            ids = MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
                ids, mm
            )
            mm.padded_input_ids = ids
        if not isinstance(ids, array) or ids.typecode != "q" or ids.itemsize != 8:
            return False
        limit = max_cacheable_prefix_len(
            len(ids), req.return_logprob, req.logprob_start_len
        )
        if not limit:
            return False
        extra = (
            req.extra_key
            if req.lora_id is None
            else (req.extra_key or "") + req.lora_id
        )
        salt = req.cache_salt or None
        if not (
            _valid_key(req.rid)
            and _valid_key(extra, optional=True)
            and _valid_key(salt, optional=True)
        ):
            return False
        self.last_stamp = max(time.monotonic_ns(), self.last_stamp + 1)
        ticket = (self.pid, self.last_stamp)
        header = json.dumps((ticket, req.rid, extra, salt, limit)).encode("utf-8")
        try:
            self.socket.send_multipart(
                [header, memoryview(ids)], zmq.DONTWAIT, copy=False
            )
        except zmq.Again:
            return False
        req.flexkv_tokenizer_ticket = ticket
        return True


@dataclass(eq=False)
class TokenizerPrefixHint:
    cache_request_handle: object
    ids: array
    extra: str | None
    salt: str | None
    limit: int
    stamp: int
    prefix: object = None
    cpu_future: object = None
    adopted: bool = False
    released: bool = False


class TokenizerPrefetchInbox:
    def __init__(self, cache, max_input_len):
        if type(max_input_len) is not int or max_input_len <= 0:
            raise ValueError("Invalid tokenizer prefix input length limit")
        self.cache = cache
        window = getattr(cache, "flexkv_prefetch_window", None)
        self.window = window if getattr(window, "bootstrap_lookahead", 0) else None
        self.limit = tokenizer_prefetch_capacity()
        self.max_input_len = max_input_len
        self.tail_tokens = cache.swa_reprefill_tail_tokens()
        ttl_s = _env_value("SGLANG_FLEXKV_EARLY_CPU_PEEK_TTL_S", 30.0)
        if not 0 < ttl_s <= 86400:
            raise ValueError("Invalid tokenizer prefix hint TTL")
        self.ttl_ns = int(ttl_s * 1e9)
        self.l2_max_waiting_reqs = _env_value(
            "SGLANG_FLEXKV_TOKENIZER_L2_MAX_WAITING_REQS", 128
        )
        self.waiting_queue_len = 0
        self.lock = threading.RLock()
        self.pending = {}
        self.closed_through = {}
        self.closed_rids = {}
        self.valid_after = 0
        self.cpu_inflight = {}
        self.stop = threading.Event()
        self.thread = None
        self.forward_resume = threading.Event()
        self.forward_resume.set()
        self.forward_deadline = 0.0
        self.forward_pause_s = _env_value("FLEXKV_FORWARD_PAUSE_MAX_MS", 500.0) / 1000
        if not 0 <= self.forward_pause_s <= 60:
            raise ValueError("Invalid tokenizer forward pause limit")

    def pause(self):
        if self.forward_pause_s:
            self.forward_deadline = time.monotonic() + self.forward_pause_s
            self.forward_resume.clear()

    def resume(self):
        self.forward_deadline = 0.0
        self.forward_resume.set()

    def _wait_forward_window(self):
        while not self.stop.is_set() and not self.forward_resume.is_set():
            remaining = self.forward_deadline - time.monotonic()
            if remaining <= 0:
                break
            self.forward_resume.wait(min(remaining, 0.1))
        return not self.stop.is_set()

    @classmethod
    def start(cls, cache, max_input_len, endpoint):
        inbox = cls(cache, max_input_len)
        if inbox.window is not None:
            inbox.window.attach_tokenizer_inbox(inbox)
        try:
            inbox.listen(endpoint)
        except Exception:
            inbox.close()
            raise
        return inbox

    def pending_count(self):
        with self.lock:
            return len(self.pending)

    def _decode_packet(self, header, frame):
        try:
            header = memoryview(
                header.buffer if isinstance(header, zmq.Frame) else header
            )
            frame = memoryview(frame.buffer if isinstance(frame, zmq.Frame) else frame)
            if header.nbytes > _MAX_HEADER_BYTES or not frame.c_contiguous:
                return None
            if (
                not frame.nbytes
                or frame.nbytes % 8
                or frame.nbytes > self.max_input_len * 8
            ):
                return None
            frame = frame.cast("B")
            packet = json.loads(bytes(header))
            if not isinstance(packet, list) or len(packet) != 5:
                return None
            ticket, rid, extra, salt, limit = packet
            if (
                not _valid_ticket(ticket)
                or ticket[1] > time.monotonic_ns() + 1_000_000_000
                or not _valid_key(rid)
                or not _valid_key(extra, optional=True)
                or not _valid_key(salt, optional=True)
                or type(limit) is not int
                or not 0 < limit < len(frame) // 8
            ):
                return None
            ids = array("q")
            ids.frombytes(frame)
            return tuple(ticket), rid, ids, extra, salt, limit
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError):
            return None

    def listen(self, endpoint):
        ready = Future()

        def run():
            try:
                with zmq.Context.instance().socket(zmq.PULL) as sock:
                    sock.setsockopt(zmq.LINGER, 0)
                    sock.setsockopt(zmq.RCVHWM, self.limit)
                    sock.setsockopt(
                        zmq.MAXMSGSIZE, max(_MAX_HEADER_BYTES, self.max_input_len * 8)
                    )
                    sock.bind(endpoint)
                    ready.set_result(None)
                    while not self.stop.is_set():
                        if not self._wait_forward_window():
                            break
                        if not sock.poll(100):
                            with self.lock:
                                self.expire()
                            continue
                        if not self._wait_forward_window():
                            break
                        batch = []
                        for _ in range(min(self.limit, 16)):
                            try:
                                frames = sock.recv_multipart(zmq.NOBLOCK, copy=False)
                            except zmq.Again:
                                break
                            if len(frames) != 2:
                                continue
                            decoded = self._decode_packet(*frames)
                            if decoded is not None:
                                batch.append(decoded)
                        if batch:
                            try:
                                self.offer_batch(batch)
                            except Exception:
                                logger.exception("FlexKV tokenizer hint failed")
            except Exception as exc:
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    logger.exception("FlexKV tokenizer hint receiver stopped")

        self.thread = threading.Thread(
            target=run, name="flexkv-tokenizer-hints", daemon=True
        )
        self.thread.start()
        ready.result()

    def _release_hint(self, hint):
        if hint is None or hint.adopted or hint.released:
            return
        hint.released = True
        discard = getattr(self.window, "discard_tokenizer_job", None)
        if callable(discard):
            try:
                discard(hint)
            except Exception:
                logger.exception("FlexKV tokenizer early task cleanup failed")
        release = getattr(self.cache.flexkv_connector, "release_tokenizer_prefix", None)
        if callable(release) and hint.prefix is not None:
            try:
                release(hint.prefix)
            except Exception:
                logger.exception("FlexKV tokenizer prepared prefix cleanup failed")
        if hint.cpu_future is not None:
            hint.cpu_future.cancel()

    def discard(self, hint):
        with self.lock:
            if hint is None or hint.adopted:
                return
            for ticket, pending in tuple(self.pending.items()):
                if pending is hint:
                    del self.pending[ticket]
            self._release_hint(hint)

    def expire(self):
        cutoff = time.monotonic_ns() - self.ttl_ns
        for ticket, hint in tuple(self.pending.items()):
            if ticket[1] <= cutoff:
                del self.pending[ticket]
                self._release_hint(hint)
        self.closed_through = {
            pid: stamp for pid, stamp in self.closed_through.items() if stamp > cutoff
        }
        self.closed_rids = {
            rid: stamp for rid, stamp in self.closed_rids.items() if stamp > cutoff
        }
        self.cpu_inflight = {
            future: length
            for future, length in self.cpu_inflight.items()
            if not future.done()
        }

    def _can_offer(self, ticket, handle):
        pid, stamp = ticket
        return (
            not self.stop.is_set()
            and stamp
            > max(
                self.valid_after,
                self.closed_through.get(pid, 0),
                time.monotonic_ns() - self.ttl_ns,
            )
            and handle.rid not in self.closed_rids
            and ticket not in self.pending
            and len(self.pending) < self.limit
            and (self.window is None or not self.window.has_tokenizer_attempt(handle))
            and all(h.cache_request_handle != handle for h in self.pending.values())
        )

    def offer(self, ticket, rid, ids, extra, salt, limit):
        self.offer_batch([(ticket, rid, ids, extra, salt, limit)])

    def offer_batch(self, items):
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
        from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
            _request_key,
        )

        with self.lock:
            self.expire()
            accepted = []
            seen_tickets = set()
            seen_handles = set()
            for ticket, rid, ids, extra, salt, limit in items:
                if len(accepted) >= self.limit - len(self.pending):
                    break
                if (
                    not _valid_ticket(ticket)
                    or not _valid_key(rid)
                    or not _valid_key(extra, optional=True)
                    or not _valid_key(salt, optional=True)
                    or not isinstance(ids, array)
                    or ids.typecode != "q"
                    or type(limit) is not int
                    or not 0 < limit < len(ids) <= self.max_input_len
                ):
                    continue
                ticket = tuple(ticket)
                handle = CacheRequestHandle(rid, 0)
                if (
                    ticket in seen_tickets
                    or handle in seen_handles
                    or not self._can_offer(ticket, handle)
                ):
                    continue
                seen_tickets.add(ticket)
                seen_handles.add(handle)
                accepted.append((ticket, handle, ids, extra, salt, limit))

        connector = self.cache.flexkv_connector
        prepared = []
        for ticket, handle, ids, extra, salt, limit in accepted:
            with self.lock:
                if not self._can_offer(ticket, handle):
                    continue
            job_rid = _request_key(handle)
            limit = _prefix_limit(len(ids), limit, self.tail_tokens)
            try:
                query = self.cache.make_tokenizer_prefix_query(
                    ids, extra, salt, limit, job_rid
                )
                if query is None:
                    continue
                _, tokens, namespace = query
                hint = TokenizerPrefixHint(handle, ids, extra, salt, limit, ticket[1])
                hint.prefix = connector.prepare_tokenizer_prefix(tokens, namespace)
            except Exception:
                logger.exception("FlexKV tokenizer prefix preparation failed")
                continue
            if hint.prefix is not None:
                prepared.append((ticket, job_rid, hint, tokens, namespace))

        with self.lock:
            admitted = []
            for ticket, job_rid, hint, tokens, namespace in prepared:
                if not self._can_offer(ticket, hint.cache_request_handle):
                    self._release_hint(hint)
                    continue
                self.pending[ticket] = hint
                admitted.append((hint, job_rid, len(tokens), namespace))
            if not admitted:
                return
            if self.window is not None:
                self.window.start_tokenizer_jobs(admitted, connector)
            self._probe_cpu([hint for hint, _, _, _ in admitted])

    def _probe_cpu(self, hints):
        probe = getattr(self.cache, "cpu_prefix_probe", None)
        if probe is None or (
            self.l2_max_waiting_reqs > 0
            and self.waiting_queue_len > self.l2_max_waiting_reqs
        ):
            return
        max_rpcs = min(probe.batch_size, 4, self.limit)
        token_budget = probe.max_tokens * 2 - sum(self.cpu_inflight.values())
        if len(self.cpu_inflight) >= max_rpcs:
            return
        selected = []
        for hint in hints:
            length = len(hint.prefix.tokens)
            if length > token_budget:
                continue
            selected.append(hint)
            token_budget -= length
            if len(selected) == probe.batch_size:
                break
        if not selected:
            return
        connector = self.cache.flexkv_connector
        batch_probe = getattr(connector, "probe_tokenizer_prefixes", None)
        if len(selected) > 1 and callable(batch_probe):
            rpc_future = batch_probe([hint.prefix for hint in selected])
            if rpc_future is None:
                return
            children = []
            for hint in selected:
                hint.cpu_future = Future()
                children.append(hint.cpu_future)

            def fanout(done):
                try:
                    hits, errors = done.result()
                    if len(hits) != len(children) or len(errors) != len(children):
                        raise ValueError("Invalid FlexKV tokenizer probe batch result")
                except Exception as exc:
                    for child in children:
                        if not child.done():
                            child.set_exception(exc)
                    return
                for child, hit, error in zip(children, hits, errors):
                    if not child.done():
                        child.set_result(([hit], [error]))

            rpc_future.add_done_callback(fanout)
            self.cpu_inflight[rpc_future] = sum(len(h.prefix.tokens) for h in selected)
        else:
            for hint in selected:
                if len(self.cpu_inflight) >= max_rpcs:
                    break
                future = connector.probe_tokenizer_prefix(hint.prefix)
                if future is not None:
                    hint.cpu_future = future
                    self.cpu_inflight[future] = len(hint.prefix.tokens)

    def claim(self, ticket=None, rid=None):
        with self.lock:
            self.expire()
            hint = None
            if _valid_ticket(ticket):
                pid, stamp = ticket
                self.closed_through[pid] = max(stamp, self.closed_through.get(pid, 0))
                hint = self.pending.pop(tuple(ticket), None)
            if rid is None and hint is not None:
                rid = hint.cache_request_handle.rid
            if rid is not None:
                self.closed_rids[rid] = time.monotonic_ns()
                for other_ticket, other_hint in tuple(self.pending.items()):
                    if other_hint.cache_request_handle.rid == rid:
                        del self.pending[other_ticket]
                        self._release_hint(other_hint)
            if len(self.closed_rids) + len(self.closed_through) > self.limit * 16:
                self.valid_after = time.monotonic_ns()
                self.closed_rids.clear()
                self.closed_through.clear()
            return hint

    def adopt(self, hint, req):
        if hint is None:
            return False
        with self.lock:
            if hint.adopted:
                return getattr(req, "flexkv_tokenizer_prefix", None) is hint.prefix
            ids = req.origin_input_ids
            if (
                self.stop.is_set()
                or hint.released
                or hint.stamp <= self.valid_after
                or time.monotonic_ns() - hint.stamp >= self.ttl_ns
                or req.cache_request_handle != hint.cache_request_handle
                or req.extra_key != hint.extra
                or (req.cache_salt or None) != (hint.salt or None)
                or req.session is not None
                or req.output_ids
                or req.is_dllm()
                or req.positional_embed_overrides is not None
                or _prefix_limit(
                    len(ids), req._compute_max_prefix_len(len(ids)), self.tail_tokens
                )
                != hint.limit
                or not _same_token_ids(ids, hint.ids)
            ):
                self._release_hint(hint)
                return False
            from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
                _request_key,
            )

            try:
                self.cache.flexkv_connector.bind_tokenizer_prefix(
                    _request_key(req.cache_request_handle), hint.prefix
                )
                if self.window is not None:
                    self.window.adopt_tokenizer_job(hint, req)
            except Exception:
                logger.exception("FlexKV tokenizer hint adoption failed")
                self._release_hint(hint)
                return False
            req.flexkv_tokenizer_prefix = hint.prefix
            req.flexkv_tokenizer_prefix_source = (
                ids, len(ids), req.extra_key, req.cache_salt,
                bool(getattr(self.cache, "is_eagle", False)),
            )
            if hint.cpu_future is not None:
                req.flexkv_tokenizer_cpu_probe = (
                    req.cache_request_handle,
                    hint.cpu_future,
                    hint.stamp / 1e9,
                )
            hint.adopted = True
            return True

    def _clear(self, *, cancel_cpu=True):
        self.valid_after = time.monotonic_ns()
        for hint in self.pending.values():
            self._release_hint(hint)
        self.pending.clear()
        self.closed_through.clear()
        self.closed_rids.clear()
        if cancel_cpu:
            for future in self.cpu_inflight:
                future.cancel()
        self.cpu_inflight.clear()

    def reset_cache(self):
        with self.lock:
            self._clear()
            self.cache.reset()

    def close(self):
        self.stop.set()
        self.resume()
        if self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join()
        with self.lock:
            self._clear(cancel_cpu=False)
