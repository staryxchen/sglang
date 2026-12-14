import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 257)], 4096, 256
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 3840)], 4096, 256
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
            )
        )


class TestSchedulePolicyTTFT(CustomTestCase):
    def make_policy(self, cache):
        return SchedulePolicy(
            policy="ttft-target",
            tree_cache=cache,
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
            ttft_target_s=1.25,
            ttft_throughput=10,
        )

    def test_replans_old_and_new_requests_with_cache_disabled(self):
        policy = self.make_policy(RadixCache.create_simulated(disable=True))
        old = _make_req("old", "", range(7))
        old.time_stats.prefill_ttft_arrival_time = 9.5
        short = _make_req("short", "", [10, 11])
        short.time_stats.prefill_ttft_arrival_time = 9.75
        queue = [old, short]
        policy.calc_priority(queue, schedule_time=9.75)
        self.assertEqual(queue, [short, old])

        newest = _make_req("newest", "", [12])
        newest.time_stats.prefill_ttft_arrival_time = 10.0
        queue.append(newest)
        policy.calc_priority(queue, schedule_time=10.0)
        self.assertEqual(queue, [old, newest, short])
        self.assertEqual(old.time_stats.prefill_ttft_arrival_time, 9.5)

    def test_prefix_estimate_changes_order_without_taking_ownership(self):
        cache = RadixCache.create_simulated()
        cached = _make_req("cached", "", range(20))
        cache.insert(InsertParams(key=RadixKey(cached.origin_input_ids[:18])))
        cold = _make_req("cold", "", [50] * 5)
        restored = _make_req("restored", "", [60] * 20)
        restored.prefix_len = 17
        queue = [cold, restored, cached]
        match = cache.match_prefix

        def probe(params):
            self.assertIsNone(params.req)
            self.assertIsNot(params.key.token_ids, restored.origin_input_ids)
            return match(params)

        with (
            patch.object(cache, "match_prefix", side_effect=probe),
            patch.object(
                cache, "has_uncommitted_restore", side_effect=lambda r: r is restored
            ),
        ):
            self.make_policy(cache).calc_priority(queue, schedule_time=10.0)
        self.assertEqual(queue, [cached, restored, cold])
        self.assertEqual(cached.num_matched_prefix_tokens, 18)
        self.assertEqual(cached.prefix_len, 0)
        self.assertEqual(restored.prefix_len, 17)

    def test_ready_prefix_is_clamped_to_logprob_boundary(self):
        cache = RadixCache.create_simulated()
        ready = _make_req("ready", "", range(30))
        ready.return_logprob = True
        ready.logprob_start_len = 20
        other = _make_req("other", "", [50] * 5)
        queue = [ready, other]
        with patch.object(
            cache, "ready_prefetch_lengths", create=True, return_value={"ready": 30}
        ):
            self.make_policy(cache).calc_priority(queue)
        self.assertEqual(queue, [other, ready])
        self.assertEqual(ready.num_matched_prefix_tokens, 20)
        self.assertEqual((ready.prefix_len, ready.host_hit_length), (0, 0))

    def make_local_cache(self):
        return SimpleNamespace(
            disable=False,
            cpu_prefix_probe=object(),
            local_prefix_length=Mock(return_value=4),
            observed_cpu_prefix_end=Mock(return_value=None),
            observed_ready_prefetch_end=Mock(return_value=0),
            ready_prefetch_lengths=Mock(side_effect=AssertionError("local RPC")),
        )

    def test_local_snapshot_reuses_l1_but_observes_new_cpu_and_l3_ready(self):
        cache = self.make_local_cache()
        policy = self.make_policy(cache)
        policy.get_step = lambda: step
        policy.ttft_sort_prefix_refresh_steps = 8
        req = _make_req("r", "", range(21))
        step = 0
        policy.calc_priority([req], local_prefix_only=True)
        self.assertEqual(policy.ttft_sort_prefix_counts, (1, 0))
        step = 1
        cache.observed_cpu_prefix_end.return_value = 0
        policy.calc_priority([req], local_prefix_only=True)
        self.assertEqual(policy.ttft_sort_prefix_counts, (0, 1))
        cache.observed_ready_prefetch_end.return_value = 16
        step = 2
        policy.calc_priority([req], local_prefix_only=True)
        self.assertEqual(req.num_matched_prefix_tokens, 16)
        self.assertEqual(req._ttft_sort_prefix_snapshot.step, 0)
        cache.local_prefix_length.assert_called_once()
        cache.ready_prefetch_lengths.assert_not_called()
        self.assertEqual(req.prefix_len, 0)
        step = 8
        policy.calc_priority([req], local_prefix_only=True)
        self.assertEqual(policy.ttft_sort_prefix_counts, (1, 0))
        self.assertEqual(cache.local_prefix_length.call_count, 2)

    def test_local_snapshot_invalidates_on_query_identity_changes(self):
        for changed in ("ids", "length", "extra", "salt"):
            with self.subTest(changed=changed):
                cache = self.make_local_cache()
                policy = self.make_policy(cache)
                policy.get_step = lambda: 1
                policy.ttft_sort_prefix_refresh_steps = 8
                req = _make_req("r", "", range(21))
                policy.calc_priority([req], local_prefix_only=True)
                if changed == "ids":
                    req.origin_input_ids = array("q", req.origin_input_ids)
                elif changed == "length":
                    req.origin_input_ids.append(99)
                elif changed == "extra":
                    req.extra_key = "other"
                else:
                    req.cache_salt = "other"
                policy.calc_priority([req], local_prefix_only=True)
                self.assertEqual(cache.local_prefix_length.call_count, 2)

    def test_local_ttft_reload_cost_and_pool_pressure_change_work_not_hit_metrics(self):
        cache = self.make_local_cache()
        cache.observed_cpu_prefix_end.return_value = 16
        policy = self.make_policy(cache)
        req = _make_req("r", "", range(21))
        other = _make_req("other", "", range(21))
        policy.get_full_pool_usage = lambda: usage
        for usage, expected_work in ((0.8, 9), (0.98, 13)):
            with patch(
                "sglang.srt.managers.schedule_policy.plan_prefill_order",
                return_value=[0, 1],
            ) as plan:
                policy.calc_priority([req, other], local_prefix_only=True)
                self.assertEqual(plan.call_args.args[0][0][0], expected_work)
                self.assertEqual(req.num_matched_prefix_tokens, 16)
        self.assertEqual(policy._effective_l2_reload_weight(False), 0.0)
        cache.cpu_prefix_probe = None
        self.assertEqual(policy._effective_l2_reload_weight(True), 0.0)
        policy._ttft_l2_reload_weight_explicit = True
        self.assertEqual(policy._effective_l2_reload_weight(True), 0.65)


class TestWaitingPrefixAllocation(CustomTestCase):
    def test_temporary_tree_is_bounded_and_serving_tokens_are_not_copied(self):
        policy = SchedulePolicy(
            policy="lpm",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        requests = [
            _make_req("first", "", range(10000)),
            _make_req("duplicate", "", range(10000)),
            _make_req("other", "", range(20000, 30000)),
        ]
        for req in requests:
            req.extra_key, req.cache_salt = "adapter", "tenant"
        import sglang.srt.managers.schedule_policy as module

        match = module.match_kv_cache
        with (
            patch.object(module, "IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD", 1),
            patch.object(module, "IN_BATCH_PREFIX_CACHING_DEPRIORITIZE_THRESHOLD", 64),
            patch.object(module, "match_kv_cache", wraps=match) as serving,
            patch.object(
                policy.waiting_queue_radix_tree,
                "insert",
                wraps=policy.waiting_queue_radix_tree.insert,
            ) as insert,
        ):
            deprioritized = policy._compute_prefix_matches(requests, CacheAwarePolicy.LPM)
        self.assertEqual(deprioritized, {"duplicate"})
        self.assertEqual(serving.call_count, 3)
        for req, call in zip(requests, serving.call_args_list):
            self.assertIs(call.args[2], req.origin_input_ids)
            self.assertEqual(len(call.args[2]), 10000)
        self.assertEqual(insert.call_count, 2)
        for call in insert.call_args_list:
            params = call.args[0]
            self.assertEqual(len(params.key), 64)
            self.assertEqual(len(params.value), 64)
            self.assertEqual((params.key.extra_key, params.key.cache_salt), ("adapter", "tenant"))

    def test_common_touch_and_match_reuse_prompt_but_include_outputs(self):
        from sglang.srt.mem_cache.common import match_kv_cache, touch_waiting_prefix

        cache = RadixCache.create_simulated()
        req = _make_req("request", "", range(10000))
        with (
            patch.object(cache, "match_prefix", wraps=cache.match_prefix) as match,
            patch.object(cache, "touch_prefix", wraps=cache.touch_prefix) as touch,
        ):
            match_kv_cache(req, cache)
            touch_waiting_prefix(req, cache)
            self.assertIs(match.call_args.args[0].key.token_ids, req.origin_input_ids)
            self.assertIs(touch.call_args.args[0].token_ids, req.origin_input_ids)
            req.output_ids = array("q", [10000, 10001])
            match_kv_cache(req, cache)
            touch_waiting_prefix(req, cache)
            expected = req.origin_input_ids + req.output_ids
            self.assertEqual(match.call_args.args[0].key.token_ids, expected)
            self.assertEqual(touch.call_args.args[0].token_ids, expected)


if __name__ == "__main__":
    unittest.main()
