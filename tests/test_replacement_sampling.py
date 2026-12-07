"""Sampling contract for the 2,016,000-window release and multi-epoch resume."""
from itertools import islice

import numpy as np

from shifted_attention.data import DTYPE, consumption_order
from shifted_attention.replacement_sampling import _round_grouped, _shuffle_training_quarters, epoch_budget
from shifted_attention.train import RankIndices, prior_indices


def population():
    table = np.zeros(600, dtype=DTYPE)
    j = np.arange(len(table))
    table["recipe"] = 1 + (j >= 500)
    table["k"] = j % 5 != 0
    table["mode"] = table["k"]
    table["n"] = np.where(j % 2, 4, 8)
    table["duration_bin"] = np.where(table["k"] == 0, -1, (j // 5) % 3)
    table["w"] = np.where(table["recipe"] == 1, 512, 8192)
    table["severity"] = -1
    return table


def branch_counts(table, selected):
    sample = table[selected]
    return [np.sum((sample["recipe"] == r) & ((sample["k"] > 0) == fault))
            for r in (1, 2) for fault in (False, True)]


def test_replacement_window_quota_permutation_and_seed():
    table = population()
    first = consumption_order(table, 17, 300)
    np.testing.assert_array_equal(np.sort(first), np.arange(len(table)))
    assert branch_counts(table, first[:300]) == [50, 200, 10, 40]
    np.testing.assert_array_equal(first, consumption_order(table, 17, 300))
    assert not np.array_equal(first, consumption_order(table, 18, 300))
    chosen = table[first[:300]]
    for width in (4, 8):
        assert (chosen["n"] == width).sum() == 150
    for recipe in (1, 2):
        for n in (4, 8):
            cell = (table["recipe"] == recipe) & (table["n"] == n) & (table["k"] > 0)
            for bucket in range(3):
                mask = cell & (table["duration_bin"] == bucket)
                assert abs(2 * mask[first[:300]].sum() - mask.sum()) <= 1


def test_grouped_rounding_preserves_each_parent_and_allows_rare_cells():
    rng = np.random.default_rng(191)
    sizes = np.array([1, 1, 1, 1, 4, 4, 2])
    visited = set()
    for _ in range(60):
        seats = _round_grouped(sizes, [0,4], np.array([1,5]), rng)
        assert (seats[:4].sum(), seats[4:].sum()) == (1,5)
        np.testing.assert_array_equal(seats[4:], [2,2,1])
        visited.add(np.argmax(seats[:4]))
    assert visited == {0,1,2,3}


def test_quarter_exposure_and_arbitrary_small_budget():
    table = population()
    for size in (1, 2, 3, 4, 5, 19, 101, len(table)):
        order = consumption_order(table, 19, size)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(table)))
    source = np.arange(360)
    # All contiguous strata of 17 or more rows contain several complete
    # four-row groups, so even an early checkpoint receives those strata.
    for seed in (7, 19):
        order = _shuffle_training_quarters(source, np.random.default_rng(seed))
        for quarter in np.split(order, 4):
            for start in range(0, 340, 17):
                assert ((start <= quarter) & (quarter < start + 17)).sum() in (3,4,5)


def test_final_partial_epoch_and_six_rank_resume():
    table = population()
    budget = 840
    assert [epoch_budget(table, budget, i) for i in range(3)] == [600, 240, 600]
    expected = prior_indices(table, 17, budget, budget)
    assert branch_counts(table, expected[600:]) == [40,160,8,32]
    np.testing.assert_array_equal(np.sort(expected[:600]), np.arange(600))
    assert len(np.unique(expected[600:])) == 240
    # Resume before the first pass ends. Combine six physical iterators in update order.
    cursor, ranks, per_rank = 576, 6, 4
    steps = (budget - cursor) // (ranks * per_rank)
    physical = [np.array(list(islice(RankIndices(table, 17, budget, cursor, rank,
                                                ranks, per_rank), steps * per_rank))).reshape(steps, per_rank)
                for rank in range(ranks)]
    np.testing.assert_array_equal(np.stack(physical, axis=1).ravel(), expected[cursor:])
    table["recipe"] = 0
    assert epoch_budget(table, budget, 1) == len(table)
