"""CPU invariants for required-image batching and bounded tail prefetch.

Run: python3 test/manual/test_dsv41_vision_plan.py
"""

import importlib.util
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

PATH = (
    Path(__file__).resolve().parents[2] / "python/sglang/srt/models/"
    "deepseek_v41_vision_plan.py"
)
SPEC = importlib.util.spec_from_file_location("dsv41_vision_plan_cpu", PATH)
PLAN = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PLAN
SPEC.loader.exec_module(PLAN)


def images(sizes):
    return [NS(shape=(size, 1), key=index) for index, size in enumerate(sizes)]


class VisionPlanTests(unittest.TestCase):
    def check_invariants(self, work, cap, world_size):
        self.assertEqual(len(work.batches), world_size)
        self.assertEqual(len(work.owners), len(work.items))
        seen = []
        for rank, batches in enumerate(work.batches):
            for batch in batches:
                self.assertTrue(batch)
                self.assertLessEqual(PLAN.batch_size(batch, work.items), cap)
                for index in batch:
                    self.assertEqual(work.owners[index], rank)
                seen.extend(batch)
        self.assertEqual(sorted(seen), list(range(len(work.items))))

    def test_all_required_images_are_retained_and_split_by_cap(self):
        work = PLAN.plan_required(images([4] * 6), world_size=1, cap=12, target=4)
        self.check_invariants(work, 12, 1)
        self.assertEqual(
            [PLAN.batch_size(b, work.items) for b in work.batches[0]], [12, 12]
        )

    def test_oversize_or_invalid_single_image_rejected(self):
        for size in (-1, 0, 13):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "cap 12"):
                PLAN.plan_required(images([size]), 4, 12, 4)
        work = PLAN.plan_required(images([12]), 4, 12, 4)
        self.check_invariants(work, 12, 4)

    def test_largest_first_cost_balancing_is_deterministic(self):
        work = PLAN.plan_required(images([1, 9, 4, 8]), 2, 10, 0)
        # Largest image goes to rank 0, next two to rank 1 until its estimated
        # attention/projection cost exceeds rank 0, then the smallest to rank 0.
        self.assertEqual(work.owners, [0, 0, 1, 1])
        self.assertEqual(work.batches, [[[1, 0]], [[3], [2]]])
        self.check_invariants(work, 10, 2)

    def test_tail_rebalances_complete_images_without_more_forwards(self):
        required = images([4, 4, 2, 2])
        raw = PLAN.plan_required(required, 1, 10, 0)
        filled = PLAN.plan_required(required, 1, 10, 6)
        self.assertEqual(
            [PLAN.batch_size(b, raw.items) for b in raw.batches[0]], [10, 2]
        )
        self.assertEqual(
            [PLAN.batch_size(b, filled.items) for b in filled.batches[0]], [6, 6]
        )
        self.assertEqual(len(raw.batches[0]), len(filled.batches[0]))
        self.check_invariants(filled, 10, 1)

    def test_greedy_repartition_failure_preserves_feasible_batches(self):
        # LPT repartition cannot place the final size-3 image, even though the
        # existing two bins fit. Keep a feasible plan and every required image.
        work = PLAN.plan_required(images([8, 7, 6, 5, 3]), 1, 15, 15)
        self.assertEqual(len(work.batches[0]), 2)
        self.check_invariants(work, 15, 1)

    def test_prefetch_fills_empty_ranks_then_stops_at_target(self):
        work = PLAN.plan_required(images([2]), 4, 10, 4)
        for key in range(7):
            self.assertTrue(
                PLAN.append_prefetch(work, NS(shape=(2, 1), key=100 + key), 10, 4)
            )
        self.assertEqual(
            [PLAN.batch_size(batches[-1], work.items) for batches in work.batches],
            [4, 4, 4, 4],
        )
        self.assertEqual(PLAN.underfilled_ranks(work, 4), [])
        self.assertFalse(PLAN.append_prefetch(work, NS(shape=(1, 1)), 10, 4))
        self.assertEqual([len(b) for b in work.batches], [1, 1, 1, 1])
        self.check_invariants(work, 10, 4)

    def test_prefetch_never_creates_an_extra_forward_on_occupied_rank(self):
        work = PLAN.plan_required(images([10, 5]), 1, 10, 8)
        before = len(work.items)
        self.assertFalse(PLAN.append_prefetch(work, NS(shape=(6, 1)), 10, 8))
        self.assertEqual(len(work.items), before)
        self.assertEqual(len(work.batches[0]), 2)
        self.assertTrue(PLAN.append_prefetch(work, NS(shape=(3, 1)), 10, 8))
        self.assertFalse(PLAN.append_prefetch(work, NS(shape=(1, 1)), 10, 8))
        self.assertEqual(len(work.batches[0]), 2)
        self.check_invariants(work, 10, 1)

    def test_zero_target_disables_prefetch_including_empty_ranks(self):
        work = PLAN.plan_required(images([2]), 4, 10, 0)
        self.assertEqual(PLAN.underfilled_ranks(work, 0), [])
        self.assertFalse(PLAN.append_prefetch(work, NS(shape=(2, 1)), 10, 0))
        self.assertEqual(len(work.items), 1)
        self.check_invariants(work, 10, 4)

    def test_fixed_seed_randomized_required_and_prefetch_invariants(self):
        rng = random.Random(20260929)
        for case in range(300):
            cap = rng.randint(1, 100)
            target = rng.randint(1, cap)
            world_size = rng.randint(1, 8)
            required = images([rng.randint(1, cap) for _ in range(rng.randint(0, 80))])
            work = PLAN.plan_required(required, world_size, cap, target)
            again = PLAN.plan_required(required, world_size, cap, target)
            with self.subTest(case=case):
                self.assertEqual(
                    (work.owners, work.batches), (again.owners, again.batches)
                )
                self.check_invariants(work, cap, world_size)
                forward_caps = [max(1, len(b)) for b in work.batches]
                required_ids = {id(item) for item in required}
                for key in range(80):
                    item = NS(shape=(rng.randint(1, cap), 1), key=1000 + key)
                    if not PLAN.append_prefetch(work, item, cap, target):
                        break
                    self.check_invariants(work, cap, world_size)
                    self.assertTrue(
                        all(len(b) <= n for b, n in zip(work.batches, forward_caps))
                    )
                self.assertTrue(required_ids <= {id(item) for item in work.items})


if __name__ == "__main__":
    unittest.main()
