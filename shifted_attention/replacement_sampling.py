"""Finite-budget, without-replacement sampling for the direct-state replacement release."""
import numpy as np


SAMPLER_VERSION = "replacement-window-stratified-v1"
PHYSICAL_WIDTHS = np.array((256, 512, 1024, 2048, 4096, 8192))


def is_replacement(table):
    # One reader table is built from exactly one authenticated split and edition.
    return "recipe" in table.dtype.names and bool(table["recipe"][0])


def epoch_budget(table, total_visits, epoch):
    size = len(table)
    if not is_replacement(table):
        return min(size, total_visits)
    remaining = total_visits - epoch * size
    # DataLoader may prefetch past the final training update.
    return min(size, remaining) if remaining > 0 else size


def _round_grouped(counts, start, parent_seats, rng):
    """Unbiased integer seats within each contiguous parent, summing to its exact quota."""
    total = np.add.reduceat(counts, start)
    children = np.diff(np.r_[start, len(counts)])
    capacity = np.repeat(total, children)
    base, remainder = np.divmod(np.repeat(parent_seats, children) * counts, capacity)
    end = np.cumsum(remainder)
    prior = end - remainder
    # Systematic rounding of fractional seats, with one uniform integer offset per parent.
    offset = np.repeat(rng.integers(total) - prior[start], children)
    return base + (end + offset) // capacity - (prior + offset) // capacity


def _shuffle_training_quarters(sorted_rows, rng):
    """Mix each update while covering common strata in every quarter of the run."""
    # Rows of one leaf (and each of its parents) are contiguous. Each group of
    # four contributes one random row to each quarter. Only its two incomplete
    # boundary groups can move a stratum away from its ideal quarter allocation.
    if len(sorted_rows) < 4:
        return rng.permutation(sorted_rows)
    packed = np.full(((len(sorted_rows) + 3) // 4, 4), -1, dtype=sorted_rows.dtype)
    packed.ravel()[:len(sorted_rows)] = sorted_rows
    packed = rng.permuted(packed, axis=1)
    quarters = []
    for column in packed.T:
        rows = column[column >= 0]
        rng.shuffle(rows)
        quarters.append(rows)
    return np.concatenate(quarters)


def replacement_order(table, seed, budget, epoch):
    """Round the finite budget down the hierarchy, then mix within training quarters."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    recipes = table["recipe"].astype(np.int64)
    if np.any((recipes < 1) | (recipes > 2)):
        raise ValueError("invalid recipe in replacement training index")
    key = (recipes - 1) * 2 + (table["k"] > 0)
    width = np.searchsorted(PHYSICAL_WIDTHS, table["w"])
    if np.any(width == len(PHYSICAL_WIDTHS)) or not np.array_equal(PHYSICAL_WIDTHS[width], table["w"]):
        raise ValueError("invalid physical width in replacement training index")
    # Reference: prioritize designated template and strength before its rendered geometry.
    # Sustained: no designated focal tickets, so duration and physical width follow K/mode.
    fields = ((8, table["n"]), (5, 4 * table["k"] + table["mode"]), (7, table["focal"]),
              (2, table["severity"] + 1), (3, table["duration_bin"] + 1), (3, width))
    for bits, values in fields:
        key = (key << bits) + values

    # Sorting a random permutation yields uniform draws within each leaf, without Python
    # lists of two million objects. Different ranks reproduce the same canonical order.
    rows = rng.permutation(len(table))
    rows = rows[np.argsort(key[rows], kind="stable")]
    leaf_keys, starts, sizes = np.unique(key[rows], return_index=True, return_counts=True)
    levels = [leaf_keys]
    for bits, _ in reversed(fields):
        levels.append(levels[-1] >> bits)
    parent_size = np.array([budget], dtype=np.int64)
    for depth, level in enumerate(reversed(levels)):
        first = np.r_[0, np.flatnonzero(level[1:] != level[:-1]) + 1]
        counts = np.add.reduceat(sizes, first)
        if depth == 0:
            parent_start = np.array([0])
        else:
            parents = level[first] >> fields[depth - 1][0]
            parent_start = np.r_[0, np.flatnonzero(parents[1:] != parents[:-1]) + 1]
        parent_size = _round_grouped(counts, parent_start, parent_size, rng)
    selected = np.arange(len(table)) < np.repeat(starts + parent_size, sizes)
    front, back = rows[selected], rows[~selected]
    front = _shuffle_training_quarters(front, rng)
    rng.shuffle(back)
    return np.concatenate((front, back))
