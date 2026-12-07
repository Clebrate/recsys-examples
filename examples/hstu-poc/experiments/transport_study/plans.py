"""Pure-Python byte-range plans. No tensor/CUDA imports, so coverage is testable locally."""


def split_segment(remote, local, size, pieces=4):
    if size % 8 or remote % 8 or local % 8:
        raise ValueError('RDMA pattern ranges must be 8-byte aligned')
    words = size // 8
    return [[remote + (words * i // pieces) * 8,
             local + (words * i // pieces) * 8,
             ((words * (i + 1) // pieces) - (words * i // pieces)) * 8, 0]
            for i in range(pieces) if words * (i + 1) // pieces > words * i // pieces]


def batch_segments(B, L, C, layers, row, lane=None, pieces=1):
    """Remote layer-major compact histories -> local layer-major histories with candidate gaps.
    lane 0 reads the newest half; lane 1 reads the oldest half.
    """
    segs, lp = [], [0]
    cut = (L // 2 // 64) * 64
    lo, hi = (0, L) if lane is None else ((cut, L) if lane == 0 else (0, cut))
    for layer in range(layers):
        for kv in range(2):
            for user in range(B):
                remote = ((2 * layer + kv) * B * L + user * L + lo) * row
                local = ((2 * layer + kv) * B * (L + C) + user * (L + C) + lo) * row
                segs.extend(split_segment(remote, local, (hi - lo) * row, pieces))
        lp.append(len(segs))
    return segs, lp, cut


def mixed_segments(slot, user, L, max_L, C, layers, row, slots):
    segs = []
    blk = slots * (max_L + C) * row
    store_user = layers * 2 * max_L * row
    for layer in range(layers):
        for kv in range(2):
            remote = user * store_user + (2 * layer + kv) * max_L * row
            local = (2 * layer + kv) * blk + slot * (max_L + C) * row
            segs.append([remote, local, L * row, 0])
    return segs


def chunks(segs, quantum):
    """Partition the same byte ranges into bounded jobs, preserving every byte exactly once."""
    if quantum <= 0 or quantum % 8:
        raise ValueError('positive 8-byte aligned quantum required')
    out, current, used = [], [], 0
    for remote, local, size, tag in segs:
        for offset in range(0, size, quantum):
            left = min(quantum, size - offset)
            a = offset
            while left:
                n = min(left, quantum - used)
                current.append([remote + a, local + a, n, tag])
                used += n; left -= n; a += n
                if used == quantum:
                    out.append(current); current, used = [], 0
    if current:
        out.append(current)
    # Spread each job across four queues, even when it covers one contiguous range.
    return [[piece for r, l, n, _ in job for piece in split_segment(r, l, n, 4)] for job in out]


def choose_request(active, policy, now, age_s):
    if policy in ('short_first','short_network'):
        # Preempt long transfers for short ones, while retaining FIFO among longs.
        return min(active, key=lambda r: (r['L'] != 512, r['arrival']))
    if policy == 'aged_round_robin':
        oldest = min(active, key=lambda r: r['arrival'])
        if now - oldest['arrival'] >= age_s:
            return oldest
    return active[0]


def admit_request(pending, free_count, long_live, max_long):
    """Keep capacity for short requests without allocating extra receive slots."""
    if not pending or free_count == 0:
        return None
    if pending[0]['L'] == 512 or long_live < max_long:
        return pending.popleft()
    for req in pending:
        if req['L'] == 512:
            pending.remove(req)
            return req
    return None
