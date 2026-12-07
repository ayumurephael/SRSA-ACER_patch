"""Versioned, deterministic placement of a fixed global update on DDP ranks."""
from functools import lru_cache

import numpy as np

from .profiling import forward_flops


RANK_BALANCE_VERSION = "within-update-lpt-v1"
SHAPE_BALANCE_VERSION = "within-update-native-shape-v2"


@lru_cache(maxsize=8192)
def estimated_batch_work(config, batch, rows, channels):
    """Relative work, not elapsed time. Include the shape actually padded by collate."""
    patches = (rows + config.patch_width - 1) // config.patch_width
    # The mask is sampled after rank placement. Estimate its decoder component
    # using the training probability and the all-masked restoration rule.
    masked = round(batch * channels * (0.15 * patches - 0.15 ** patches))
    cost = forward_flops(config, batch, rows, channels, selected_patches=masked)
    return cost["joint"] + cost.get("slot_replay_work",0)


def _place(groups, world, effective):
    """Capacity-constrained largest-processing-time first; ties use rank order."""
    bins = [[] for _ in range(world)]
    loads = [0] * world
    for work, offsets in sorted(groups, key=lambda group: -group[0]):
        rank = min(range(world), key=loads.__getitem__)
        bins[rank].extend(offsets)
        loads[rank] = float("inf") if len(bins[rank]) == effective else loads[rank] + work
    return np.asarray(bins, dtype=np.int64)


def rank_offsets(records, block, world, effective, *, config=None, microbatch=1):
    """Map canonical offsets into [rank, local slot], retaining exact update membership.

    config=None replays the historical receipt contract even after reindexing.
    Native tiling uses retained rows t. The physical width w also includes time
    steps removed by thinning and must not be charged as padded rows.
    """
    if min(world, effective, microbatch) <= 0 or len(block) != world * effective or effective % microbatch:
        raise ValueError("rank balancing requires a complete global batch and fixed-size local microbatches")
    if config is None:
        n = records["n"][block].astype(np.float64)
        t = np.clip((records["il"][block].astype(np.float64) - 760) / (3*n + .65), 128., 2048.)
        cost = (n+3) * t * (1 + n/192 + t/3072)
        return _place([(work, [i]) for i, work in enumerate(cost)], world, effective)

    rows = records["t"][block].tolist()
    channels = records["n"][block].tolist()
    if min(rows) <= 0 or min(channels) <= 0:
        raise ValueError("native rank placement requires positive retained rows t and channels n")
    work = [estimated_batch_work(config, 1, r, n) for r, n in zip(rows, channels)]
    if microbatch == 1:
        return _place([(value, [i]) for i, value in enumerate(work)], world, effective)

    # Collation pads both axes. First form low-padding physical microbatches,
    # then place complete microbatches to equalize cumulative rank work.
    remaining = sorted(range(len(block)), key=lambda i: -work[i])
    groups = []
    while remaining:
        offsets = [remaining.pop(0)]
        r, n = rows[offsets[0]], channels[offsets[0]]
        while len(offsets) < microbatch:
            def padding_overhead(i):
                padded = estimated_batch_work(config, len(offsets)+1, max(r,rows[i]), max(n,channels[i]))
                return padded - work[i]
            partner = min(remaining, key=padding_overhead)
            remaining.remove(partner)
            offsets.append(partner)
            r, n = max(r, rows[partner]), max(n, channels[partner])
        groups.append((estimated_batch_work(config, microbatch, r, n), offsets))
    return _place(groups, world, effective)
