import random
import unittest
from itertools import permutations

from sglang.srt.managers.prefill_ttft import plan_prefill_order
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def ttfts(jobs, order, lead=0):
    result = []
    for index in order:
        work, age = jobs[index]
        lead += work
        result.append(age + lead)
    return result


class TestPrefillTTFT(CustomTestCase):
    def test_shortest_first_when_it_meets_target(self):
        jobs = [(9, 0), (5, 2), (1, 0)]
        self.assertEqual(plan_prefill_order(jobs, target_tokens=15), [2, 1, 0])

    def test_improves_total_while_preserving_target(self):
        jobs = [(8, 13), (5, 12), (2, 10)]
        order = plan_prefill_order(jobs, target_tokens=27)
        self.assertEqual(order, [2, 0, 1])
        self.assertLessEqual(max(ttfts(jobs, order)), 27)
        self.assertLess(sum(ttfts(jobs, order)), sum(ttfts(jobs, [0, 1, 2])))

    def test_active_chunk_can_make_the_target_infeasible(self):
        jobs = [(7, 5), (3, 3)]
        self.assertEqual(plan_prefill_order(jobs, target_tokens=13), [0, 1])
        self.assertEqual(
            plan_prefill_order(jobs, target_tokens=13, lead_tokens=2), [1, 0]
        )

    def test_overload_defers_a_long_request_to_meet_more_deadlines(self):
        jobs = [(7, 4), (4, 2), (3, 1)]
        order = plan_prefill_order(jobs, target_tokens=11)
        self.assertEqual(order, [2, 1, 0])
        self.assertEqual(sum(latency <= 11 for latency in ttfts(jobs, order)), 2)

    def test_overdue_request_can_run_in_slack(self):
        jobs = [(7, 10), (1, 0)]
        order = plan_prefill_order(jobs, target_tokens=10)
        self.assertEqual(order, [0, 1])
        self.assertLessEqual(ttfts(jobs, order)[1], 10)

    def test_replans_when_a_request_joins_the_existing_queue(self):
        jobs = [(1, 3), (11, 12), (12, 29)]
        old_order = plan_prefill_order(jobs, target_tokens=52)
        self.assertEqual(old_order, [0, 2, 1])

        # A token-time elapsed without dispatching any request. A fresh request
        # now joins the old order and can finish earlier using the available slack.
        jobs = [(jobs[index][0], jobs[index][1] + 1) for index in old_order]
        jobs.append((8, 0))
        order = plan_prefill_order(jobs, target_tokens=52)
        self.assertEqual(order, [0, 3, 1, 2])
        self.assertEqual(max(ttfts(jobs, order)), 51)
        self.assertEqual(sum(ttfts(jobs, order)), 110)

    def test_min_total_overload_prioritizes_shortest_work(self):
        jobs = [(9, 20), (4, 16), (2, 0)]
        target = 20
        order = plan_prefill_order(jobs, target, overload_objective="min-total")
        self.assertEqual(order, [2, 1, 0])
        self.assertEqual(
            sum(ttfts(jobs, order)),
            min(sum(ttfts(jobs, candidate)) for candidate in permutations(range(3))),
        )

    def test_min_total_early_probe_prevents_overdue_long_request_starvation(self):
        jobs = [(9, 20), (4, 16), (2, 0)]
        self.assertEqual(
            plan_prefill_order(
                jobs,
                20,
                overload_objective="min-total",
                prioritize_oldest_on_overload=True,
            ),
            [0, 2, 1],
        )
        self.assertEqual(
            plan_prefill_order(jobs, 20, overload_objective="min-total"), [2, 1, 0]
        )
        self.assertEqual(
            plan_prefill_order(
                [(9, 19), (4, 16), (2, 0)],
                20,
                overload_objective="min-total",
                prioritize_oldest_on_overload=True,
            ),
            [2, 1, 0],
        )

    def test_min_total_keeps_the_feasible_deadline_order(self):
        jobs = [(7, 5), (3, 3)]
        self.assertEqual(
            plan_prefill_order(jobs, 13, overload_objective="min-total"), [0, 1]
        )

    def test_on_time_count_against_exhaustive_search(self):
        rng = random.Random(34)
        for _ in range(96):
            jobs = [(rng.randint(1, 12), rng.randint(0, 30)) for _ in range(5)]
            lead = rng.randrange(8)
            target = rng.randrange(15, 65)
            permutations_by_latency = [
                ttfts(jobs, order, lead) for order in permutations(range(len(jobs)))
            ]
            max_count = max(
                sum(latency <= target for latency in times)
                for times in permutations_by_latency
            )
            order = plan_prefill_order(jobs, target, lead)
            self.assertCountEqual(order, range(len(jobs)))
            result = ttfts(jobs, order, lead)
            self.assertEqual(sum(latency <= target for latency in result), max_count)
            if 0 < max_count < len(jobs):
                continue

            optimum_max = min(map(max, permutations_by_latency))
            limit = max(target, optimum_max)
            self.assertLessEqual(max(result), limit)
            current = ttfts(jobs, range(len(jobs)), lead)
            if max(current) <= limit:
                self.assertLessEqual(sum(result), sum(current))
            baseline_order = sorted(
                range(len(jobs)), key=lambda i: (-jobs[i][1], jobs[i][0])
            )
            self.assertLessEqual(sum(result), sum(ttfts(jobs, baseline_order, lead)))


if __name__ == "__main__":
    unittest.main()
