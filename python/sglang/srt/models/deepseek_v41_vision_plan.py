"""Deterministic, metadata-only planning for image DP and packed ViT."""

from dataclasses import dataclass, field


@dataclass
class VisionWork:
    items: list = field(default_factory=list)
    owners: list = field(default_factory=list)
    batches: list = field(default_factory=list)


def patches(item):
    return int(item.shape[0]) * int(item.shape[1])


def batch_size(indices, items):
    return sum(patches(items[i]) for i in indices)


def _balance_tail(batches, items, cap, target):
    if len(batches) < 2 or batch_size(batches[-1], items) >= target:
        return
    left, right = batches[-2:]
    original = min(batch_size(left, items), batch_size(right, items))
    combined = sorted(left + right, key=lambda i: (-patches(items[i]), i))
    bins, sizes = [[], []], [0, 0]
    for i in combined:
        n = patches(items[i])
        choices = [r for r in range(2) if sizes[r] + n <= cap]
        if not choices:
            break
        r = min(choices, key=lambda r: (sizes[r], r))
        bins[r].append(i)
        sizes[r] += n
    else:
        if min(sizes) > original:
            # The smaller batch remains the tail, where prefetch may fill it.
            batches[-2:] = sorted(bins, key=lambda b: -batch_size(b, items))
            return
    # A direct move can work even when a greedy repartition cannot pack both bins.
    left, right = list(left), list(right)
    a, b = batch_size(left, items), batch_size(right, items)
    while b < target:
        candidates = [
            i
            for i in left
            if b + patches(items[i]) <= cap
            and min(a - patches(items[i]), b + patches(items[i])) > min(a, b)
        ]
        if not candidates:
            break
        i = min(candidates, key=lambda i: (abs(a - b - 2 * patches(items[i])), i))
        left.remove(i)
        right.append(i)
        a -= patches(items[i])
        b += patches(items[i])
    batches[-2:] = sorted([left, right], key=lambda ids: -batch_size(ids, items))


def plan_required(items, world_size, cap, target):
    """Largest-cost-first owners; first-fit batches bounded by the cap, not target."""
    work = VisionWork(list(items), [0] * len(items), [[] for _ in range(world_size)])
    loads = [0] * world_size
    for i in sorted(range(len(items)), key=lambda i: (-patches(items[i]), i)):
        n = patches(items[i])
        if n <= 0 or n > cap:
            raise ValueError(
                f"Image has {n} patches, outside the ViT forward cap {cap}"
            )
        rank = min(range(world_size), key=lambda r: (loads[r], r))
        work.owners[i] = rank
        loads[rank] += n * (8192 + n)
        for batch in work.batches[rank]:
            if batch_size(batch, work.items) + n <= cap:
                batch.append(i)
                break
        else:
            work.batches[rank].append([i])
    for batches in work.batches:
        _balance_tail(batches, work.items, cap, target)
    return work


def underfilled_ranks(work, target):
    if target <= 0:
        return []
    return [
        r
        for r, batches in enumerate(work.batches)
        if not batches or batch_size(batches[-1], work.items) < target
    ]


def append_prefetch(work, item, cap, target):
    """Fill existing tails or an empty rank; never add a new prefetch-only forward."""
    n = patches(item)
    candidates = []
    for rank in underfilled_ranks(work, target):
        batches = work.batches[rank]
        size = batch_size(batches[-1], work.items) if batches else 0
        if n > 0 and size + n <= cap:
            candidates.append((size, rank))
    if not candidates:
        return False
    _, rank = min(candidates)
    index = len(work.items)
    work.items.append(item)
    work.owners.append(rank)
    if not work.batches[rank]:
        work.batches[rank].append([])
    work.batches[rank][-1].append(index)
    return True
