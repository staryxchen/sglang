"""Bounded read-only L2 observations; only admission publishes ordering."""

import logging
import time

logger = logging.getLogger(__name__)


class FlexKVCpuPrefixProbe:
    def __init__(self, connector, batch_size, max_tokens, ttl_s):
        if batch_size <= 0 or max_tokens <= 0 or ttl_s <= 0:
            raise ValueError("Invalid FlexKV CPU prefix probe budget")
        self.connector = connector
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.ttl_s = ttl_s
        self.attempted = set()
        self.reprobed = set()
        self.inflight = None
        self.tokenizer_futures = {}
        self.observed_at = {}
        self.hints = {}
        self.delta = {}

    def advance(self, requests, make_query, request_key):
        live = {
            request_key(req.cache_request_handle): req
            for req in requests
            if req.session is None and not req.output_ids
        }
        if not self.connector.is_prefetch_leader:
            self.hints = {
                key: value for key, value in self.hints.items() if key in live
            }
            return False
        now = time.monotonic()
        for rid in (self.attempted | self.reprobed) - live.keys():
            self.connector.release_prepared_cpu_prefix(rid)
            self.attempted.discard(rid)
            self.reprobed.discard(rid)
            self.observed_at.pop(rid, None)
            self.hints.pop(rid, None)
            self.delta[rid] = None
            self.tokenizer_futures.pop(rid, None)
        for rid, req in live.items():
            receipt = getattr(req, "flexkv_tokenizer_cpu_probe", None)
            if receipt is not None:
                del req.flexkv_tokenizer_cpu_probe
                handle, future, observed_after = receipt
                if handle == req.cache_request_handle and rid not in self.attempted:
                    self.attempted.add(rid)
                    self.tokenizer_futures[rid] = (
                        future,
                        len(req.flexkv_tokenizer_prefix.tokens),
                        observed_after,
                    )
        for rid, (future, length, observed_after) in tuple(
            self.tokenizer_futures.items()
        ):
            if rid not in live or now - observed_after >= self.ttl_s:
                del self.tokenizer_futures[rid]
                if rid in live and rid not in self.reprobed:
                    self.reprobed.add(rid)
                    self.attempted.discard(rid)
            elif future.done():
                del self.tokenizer_futures[rid]
                try:
                    (hit,), (error,) = future.result()
                except Exception:
                    logger.exception("FlexKV tokenizer L2 probe failed")
                else:
                    if hit is not None and error is None:
                        self.observed_at[rid] = observed_after
                        self.delta[rid] = (length, hit)
        for rid, observed_at in tuple(self.observed_at.items()):
            if now - observed_at >= self.ttl_s:
                del self.observed_at[rid]
                self.delta[rid] = None
                if rid in live and rid not in self.reprobed:
                    self.reprobed.add(rid)
                    self.attempted.discard(rid)
        if self.inflight is not None:
            future, submitted = self.inflight
            if not future.done():
                return bool(self.delta)
            self.inflight = None
            try:
                hits, errors = future.result()
                if len(hits) != len(submitted) or len(errors) != len(submitted):
                    raise RuntimeError("Invalid FlexKV CPU prefix probe response")
                for (rid, length), hit, error in zip(submitted, hits, errors):
                    if rid in live and hit is not None and error is None:
                        self.observed_at[rid] = now
                        self.delta[rid] = (length, hit)
            except Exception:
                logger.exception("FlexKV early CPU prefix probe failed")
        queries = []
        token_budget = self.max_tokens
        for idx, (rid, req) in enumerate(live.items()):
            if rid in self.attempted:
                continue
            if rid in self.reprobed and idx >= self.batch_size * 2:
                continue
            query = make_query(req, rid)
            if query is None:
                self.attempted.add(rid)
                continue
            length = len(query[1])
            if length > token_budget:
                continue
            queries.append(query)
            token_budget -= length
            if len(queries) == self.batch_size or token_budget <= 0:
                break
        if queries:
            future = self.connector.submit_cpu_prefix_probe(queries)
            if future is not None:
                submitted = [(rid, len(tokens)) for rid, tokens, _ in queries]
                self.attempted.update(rid for rid, _ in submitted)
                self.inflight = (future, submitted)
        return bool(self.delta)

    def synchronize(self):
        self._apply_delta(self.connector.sync_cpu_prefix_probe(self.delta))

    def order_for_admission(self, waiting_queue, order_locally):
        payload = {"order": (), "hints": self.delta.copy(), "error": None}
        if self.connector.is_prefetch_leader:
            try:
                order_locally()
                payload["order"] = [
                    (req.cache_request_handle, req.num_matched_prefix_tokens)
                    for req in waiting_queue
                ]
            except Exception as exc:
                logger.exception("FlexKV prefill candidate ordering failed")
                payload["error"] = f"{type(exc).__name__}: {exc}"
        payload = self.connector.sync_cpu_prefix_probe(payload)
        if payload["error"] is not None:
            raise RuntimeError(payload["error"])
        self._apply_delta(payload["hints"])
        by_handle = {req.cache_request_handle: req for req in waiting_queue}
        ordered = []
        for handle, matched in payload["order"]:
            req = by_handle.pop(handle, None)
            if req is None:
                raise RuntimeError(
                    "FlexKV admission received an unknown request handle"
                )
            req.num_matched_prefix_tokens = matched
            ordered.append(req)
        if by_handle:
            raise RuntimeError(
                "FlexKV admission received an incomplete candidate order"
            )
        waiting_queue[:] = ordered

    def _apply_delta(self, delta):
        for rid, value in delta.items():
            if value is None:
                self.hints.pop(rid, None)
            else:
                self.hints[rid] = value
        self.delta.clear()

    def prefix_end(self, rid, query_end=None, *, local=False):
        hint = (
            self.delta.get(rid, self.hints.get(rid)) if local else self.hints.get(rid)
        )
        if hint is None:
            return None
        length, hit = hint
        if query_end is not None and length != query_end:
            return None
        return hit

    def reset(self):
        for rid in self.attempted | self.reprobed:
            self.connector.release_prepared_cpu_prefix(rid)
        self.attempted.clear()
        self.reprobed.clear()
        self.inflight = None
        self.tokenizer_futures.clear()
        self.observed_at.clear()
        self.hints.clear()
        self.delta.clear()
