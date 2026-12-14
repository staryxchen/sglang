"""Queue planning in units of uncached prefill tokens."""

from heapq import heappop, heappush


def _max_ttft(order: list[int], jobs: list[tuple[int, int]], lead_tokens: int) -> int:
    elapsed = lead_tokens
    worst = 0
    for index in order:
        work, age = jobs[index]
        elapsed += work
        ttft = age + elapsed
        if ttft > worst:
            worst = ttft
    return worst


def plan_prefill_order(
    jobs: list[tuple[int, int]],
    target_tokens: float,
    lead_tokens: int = 0,
    *,
    overload_objective: str = "max-on-time",
    prioritize_oldest_on_overload: bool = False,
) -> list[int]:
    """Order (work, age) pairs in O(n log n) time and O(n) space.

    Shortest processing time minimizes total TTFT when it meets the target.
    Otherwise, improve the earliest-deadline order and the current queue order
    with adjacent swaps. If the target is infeasible for the whole queue, use
    Moore–Hodgson to maximize the number of requests that meet it. If that
    number is zero, use the best possible maximum TTFT as the limit.
    The min-total objective uses shortest processing time on overload.
    """
    shortest = sorted(
        range(len(jobs)), key=lambda index: (jobs[index][0], -jobs[index][1])
    )
    shortest_max = _max_ttft(shortest, jobs, lead_tokens)
    if shortest_max <= target_tokens:
        return shortest

    order = sorted(shortest, key=lambda index: -jobs[index][1])
    earliest_deadline_max = _max_ttft(order, jobs, lead_tokens)
    if earliest_deadline_max > target_tokens:
        if overload_objective == "min-total":
            oldest = order[0]
            if prioritize_oldest_on_overload and jobs[oldest][1] >= target_tokens:
                shortest.remove(oldest)
                shortest.insert(0, oldest)
            return shortest
        overload_order = _plan_overloaded(order, jobs, lead_tokens, target_tokens)
        if overload_order is not None:
            return overload_order

    limit = max(target_tokens, earliest_deadline_max)
    if shortest_max <= limit:
        return shortest

    queue_order = list(range(len(jobs)))
    queue_is_feasible = order != queue_order and (
        _max_ttft(queue_order, jobs, lead_tokens) <= limit
    )

    total_work = sum(work for work, _ in jobs)
    rebuilt_total = _improve_completion_sum(order, jobs, lead_tokens, total_work, limit)
    if queue_is_feasible:
        queued_total = _improve_completion_sum(
            queue_order, jobs, lead_tokens, total_work, limit
        )
        if queued_total <= rebuilt_total:
            return queue_order
    return order


def _plan_overloaded(
    by_deadline: list[int],
    jobs: list[tuple[int, int]],
    lead_tokens: int,
    target_tokens: float,
) -> list[int] | None:
    """Keep a maximum-cardinality set of requests that can meet the target."""
    selected = []
    deferred = set()
    elapsed = lead_tokens
    for index in by_deadline:
        work, age = jobs[index]
        if lead_tokens + work + age > target_tokens:
            deferred.add(index)
            continue

        # Delay the longest job in an infeasible deadline prefix. On ties,
        # defer the newer request and keep older requests in the set.
        heappush(selected, (-work, age, index))
        elapsed += work
        if elapsed + age > target_tokens:
            neg_work, _, delayed = heappop(selected)
            elapsed += neg_work
            deferred.add(delayed)

    if not selected:
        return None

    on_time = [index for index in by_deadline if index not in deferred]
    late = [index for index in by_deadline if index in deferred]
    _improve_completion_sum(
        on_time, jobs, lead_tokens, elapsed - lead_tokens, target_tokens
    )
    return _fill_deadline_slack(on_time, late, jobs, lead_tokens, target_tokens)


def _fill_deadline_slack(
    on_time: list[int],
    late: list[int],
    jobs: list[tuple[int, int]],
    lead_tokens: int,
    target_tokens: float,
) -> list[int]:
    # Use the minimum slack of all remaining on-time requests. An older
    # deferred request can run earlier if every selected deadline still holds.
    elapsed = lead_tokens
    slack = []
    for index in on_time:
        work, age = jobs[index]
        elapsed += work
        slack.append(target_tokens - elapsed - age)
    for position in range(len(slack) - 2, -1, -1):
        slack[position] = min(slack[position], slack[position + 1])

    order = []
    late_cursor = used_slack = 0
    for index, available in zip(on_time, slack):
        while late_cursor < len(late):
            delayed = late[late_cursor]
            work = jobs[delayed][0]
            if used_slack + work > available:
                break
            order.append(delayed)
            used_slack += work
            late_cursor += 1
        order.append(index)

    order.extend(late[late_cursor:])
    return order


def _improve_completion_sum(
    order: list[int],
    jobs: list[tuple[int, int]],
    lead_tokens: int,
    total_work: int,
    limit: float,
) -> int:
    # Swapping a shorter job forward improves the sum. Only the job
    # moved back can exceed the latency bound, at the same pair end time.
    pair_end = lead_tokens + total_work
    for index in range(len(order) - 2, -1, -1):
        first, second = order[index], order[index + 1]
        first_work, first_age = jobs[first]
        if first_work > jobs[second][0] and first_age + pair_end <= limit:
            order[index], order[index + 1] = second, first
        pair_end -= jobs[order[index + 1]][0]

    pair_end = lead_tokens + jobs[order[0]][0]
    total_completion = 0
    for index in range(len(order) - 1):
        first, second = order[index], order[index + 1]
        first_work, first_age = jobs[first]
        second_work, _ = jobs[second]
        pair_end += second_work
        if first_work > second_work and first_age + pair_end <= limit:
            order[index], order[index + 1] = second, first
            total_completion += pair_end - first_work
        else:
            total_completion += pair_end - second_work
    # Already-waited time is constant across orders, so it cancels out.
    return total_completion + pair_end
