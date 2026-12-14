"""Pure host planning for a CP-interleaved bounded-replay handoff."""


def plan_tail_selection(
    lengths, tail_lengths, child_range, cp_size, cp_rank, child_rows
):
    """Retain original CP owners and pack equal-size RS segments per rank."""
    begin, end = child_range
    if cp_size <= 0 or not 0 <= cp_rank < cp_size or child_rows < 0:
        raise ValueError("Invalid CP-TBO replay geometry")
    if not 0 <= begin <= end <= sum(lengths) or begin % (cp_size * cp_size):
        raise ValueError("CP-TBO child starts must preserve interleave alignment")
    rows_by_rank = [[] for _ in range(cp_size)]
    mask_slices, cursor, child_request = [], 0, 0
    for request, (length, tail_length) in enumerate(
        zip(lengths, tail_lengths, strict=True)
    ):
        if not 0 <= tail_length <= length:
            raise ValueError("Replay tail length must fit its request extend")
        stop = cursor + length
        left, right = max(begin, cursor), min(end, stop)
        if left < right:
            keep_left = max(left, stop - tail_length)
            for rank in range(cp_size):
                first = keep_left + (rank - keep_left) % cp_size
                rows_by_rank[rank].extend(
                    (g - begin - rank) // cp_size for g in range(first, right, cp_size)
                )
            first_full = left + (cp_rank - left) % cp_size
            first_keep = keep_left + (cp_rank - keep_left) % cp_size
            count = max(0, (right - first_keep + cp_size - 1) // cp_size)
            mask_slices.append(
                (request, child_request, (first_keep - first_full) // cp_size, count)
            )
            child_request += 1
        cursor = stop
    if any(i >= child_rows for indices in rows_by_rank for i in indices):
        raise ValueError("Retained rows exceed the child CP transport")
    padded = max(map(len, rows_by_rank))
    local = rows_by_rank[cp_rank]
    packed = [
        rank * child_rows + i
        for rank, indices in enumerate(rows_by_rank)
        for i in indices + [0] * (padded - len(indices))
    ]
    return dict(
        local_indices=local + [0] * (padded - len(local)),
        real_local_indices=local,
        rs_indices=packed,
        real_rows=len(local),
        rows=padded,
        mask_slices=mask_slices,
    )
