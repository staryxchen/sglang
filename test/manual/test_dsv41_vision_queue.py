"""CPU checks for incremental image planning; no model/device imports needed."""

import gc
import importlib.util
import sys
import unittest
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "python/sglang/srt/models/deepseek_v41_vision_queue.py"
)
SPEC = importlib.util.spec_from_file_location("dsv41_vision_queue_under_test", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
ImageQueue = MODULE.ImageQueue


@dataclass
class MM:
    mm_items: list


def image(start, count=4, key=None, shape=(42, 42)):
    return SimpleNamespace(
        hash=start if key is None else key,
        modality=SimpleNamespace(name="IMAGE"),
        offsets=[(start, start + count - 1)],
        n_vit_h=shape[0],
        n_vit_w=shape[1],
    )


def batch(*requests):
    return SimpleNamespace(
        rids=[req[0] for req in requests],
        mm_inputs=[req[1] for req in requests],
        extend_prefix_lens_cpu=[req[2] for req in requests],
        extend_seq_lens_cpu=[req[3] for req in requests],
    )


class ImageQueueTests(unittest.TestCase):
    def test_rejected_duplicate_is_not_marked_ready_by_iteration(self):
        queue = ImageQueue()
        a = MM([image(10, key="large"), image(20, key="large"), image(30, key="small")])
        b = MM([image(12, key="large")])
        plan = queue.prepare(batch(("a", a, 0, 4), ("b", b, 0, 4)))
        seen = []
        for occ in plan.future:
            seen.append(occ.item.hash)
            if occ.item.hash == "small":
                plan.mark_ready(occ)
        self.assertEqual(seen, ["large", "small"])
        # Skipping large for lack of space must not consume either request's
        # copies, even after the iterator has visited later duplicates.
        following = queue.prepare(batch(("b", b, 4, 1), ("a", a, 4, 1)))
        self.assertEqual([o.item.hash for o in following.future], ["large"])

    def test_flat_order_cross_chunk_and_reordered_requests(self):
        queue = ImageQueue()
        a = MM([image(6, 8, "a")])
        b = MM([image(1, 3, "b")])
        first = queue.prepare(batch(("a", a, 0, 10), ("b", b, 0, 5)))
        self.assertEqual([occ.item.hash for occ in first.required], ["a", "b"])
        self.assertEqual(
            [(p.src, p.dst, p.count) for p in first.pieces], [(0, 6, 4), (0, 11, 3)]
        )
        original_oid = first.required[0].oid
        second = queue.prepare(batch(("b", b, 5, 2), ("a", a, 10, 6)))
        self.assertEqual(second.required[0].oid, original_oid)
        self.assertEqual([(p.src, p.dst, p.count) for p in second.pieces], [(4, 2, 4)])
        self.assertEqual(second.token_count, 8)
        self.assertEqual(queue.stats["registered_requests"], 2)

    def test_duplicate_images_keep_distinct_occurrences(self):
        queue = ImageQueue()
        a = MM([image(2, key="shared"), image(10, key="shared")])
        b = MM([image(1, key="shared")])
        plan = queue.prepare(batch(("a", a, 0, 14), ("b", b, 0, 5)))
        self.assertEqual(len(plan.required), 1)
        self.assertEqual(len({piece.oid for piece in plan.pieces}), 3)
        self.assertEqual(len({piece.key for piece in plan.pieces}), 1)
        self.assertEqual([piece.dst for piece in plan.pieces], [2, 10, 15])

    def test_future_heap_active_requests_and_accepted_cursor(self):
        queue = ImageQueue()
        a = MM([image(20, key="a1"), image(40, key="a2")])
        b = MM([image(15, key="b1"), image(30, key="b2")])
        inactive = MM([image(1, key="inactive")])
        queue.prepare(batch(("inactive", inactive, 0, 1)))
        plan = queue.prepare(batch(("a", a, 0, 10), ("b", b, 0, 10)))
        iterator = plan.future
        one = next(iterator)
        self.assertEqual(one.item.hash, "b1")
        plan.mark_ready(one)
        two = next(iterator)
        self.assertEqual(two.item.hash, "a1")
        # A rejected/not-yet-accepted head remains eligible in the next step.
        following = queue.prepare(batch(("b", b, 10, 1), ("a", a, 10, 1)))
        self.assertEqual(
            [occ.item.hash for occ in following.future], ["a1", "b2", "a2"]
        )
        self.assertNotIn("inactive", [occ.item.hash for occ in following.future])

    def test_eviction_is_rechecked_at_consumption(self):
        queue = ImageQueue()
        mm = MM([image(5, 8, "a"), image(20, key="b")])
        initial = queue.prepare(batch(("r", mm, 0, 5)))
        cache = {}
        for occ in initial.future:
            cache[occ.key] = object()
            initial.mark_ready(occ)
        # LRU can evict both while metadata has advanced past them.
        cache.clear()
        current = queue.prepare(batch(("r", mm, 5, 5)))
        misses = [occ for occ in current.required if occ.key not in cache]
        self.assertEqual([occ.item.hash for occ in misses], ["a"])
        cache[misses[0].key] = object()
        next_chunk = queue.prepare(batch(("r", mm, 10, 15)))
        self.assertEqual([occ.item.hash for occ in next_chunk.required], ["a", "b"])
        self.assertEqual(
            [occ.item.hash for occ in next_chunk.required if occ.key not in cache],
            ["b"],
        )
        self.assertEqual(
            [(p.src, p.count) for p in next_chunk.pieces], [(5, 3), (0, 4)]
        )

    def test_retraction_reuses_occurrences_and_rechecks_required(self):
        queue = ImageQueue()
        mm = MM([image(5, key="a"), image(20, key="b")])
        first = queue.prepare(batch(("r", mm, 0, 15)))
        future = next(first.future)
        first.mark_ready(future)
        queue.prepare(batch(("r", mm, 15, 10)))
        replay = queue.prepare(batch(("r", mm, 4, 10)))
        self.assertEqual(replay.required[0].oid, first.required[0].oid)
        self.assertEqual([occ.item.hash for occ in replay.required], ["a"])
        self.assertEqual([occ.item.hash for occ in replay.future], ["b"])
        self.assertEqual(queue.stats["registered_requests"], 1)
        self.assertEqual(queue.stats["retractions"], 1)

    def test_mm_lifetime_cleanup_and_reused_rid(self):
        queue = ImageQueue()
        mm = MM([image(0)])
        old = queue.prepare(batch(("r", mm, 0, 4)))
        new_mm = MM([image(0)])
        new = queue.prepare(batch(("r", new_mm, 0, 4)))
        self.assertNotEqual(old.required[0].oid, new.required[0].oid)
        ref = weakref.ref(mm)
        del mm
        gc.collect()
        self.assertIsNone(ref())
        self.assertIn("r", queue.requests)
        ref = weakref.ref(new_mm)
        del new_mm
        gc.collect()
        self.assertIsNone(ref())
        self.assertNotIn("r", queue.requests)
        # In-flight metadata remains readable without keeping the request alive.
        self.assertEqual(new.required[0].start, 0)

    def test_many_chunks_do_not_rescan_items_or_prefetched_heads(self):
        queue = ImageQueue()
        mm = MM([image(index * 10, key=index) for index in range(1000)])
        first = queue.prepare(batch(("r", mm, 0, 5)))
        iterator = first.future
        for _ in range(100):
            first.mark_ready(next(iterator))
        visits = queue.stats["future_visits"]
        second = queue.prepare(batch(("r", mm, 5, 5)))
        self.assertEqual(next(second.future).item.hash, 101)
        self.assertEqual(queue.stats["future_visits"] - visits, 1)
        for index in range(1, 100):
            queue.prepare(batch(("r", mm, index * 10, 10)))
        self.assertEqual(queue.stats["registered_occurrences"], 1000)
        self.assertEqual(queue.stats["current_visits"], 100)

    def test_metadata_validation_and_text_rows(self):
        queue = ImageQueue()
        mm = MM([image(3)])
        plan = queue.prepare(batch(("text", None, 0, 11), ("image", mm, 0, 8)))
        self.assertEqual(plan.pieces[0].dst, 14)
        with self.assertRaisesRegex(ValueError, "unique request"):
            queue.prepare(batch(("r", mm, 0, 1), ("r", mm, 0, 1)))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            queue.prepare(batch(("bad", MM([image(0), image(2)]), 0, 10)))


if __name__ == "__main__":
    unittest.main()
