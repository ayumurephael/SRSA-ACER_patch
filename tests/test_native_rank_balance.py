"""Long-window allocation preserves update membership, padding geometry and placement replay."""
from dataclasses import replace

import numpy as np
import pytest

from shifted_attention.config import ModelConfig
from shifted_attention.data import DTYPE
from shifted_attention.rank_balance import estimated_batch_work, rank_offsets


def test_native_spans_use_retained_rows_and_clean_plus_masked_views():
    cfg = ModelConfig.for_system("F", stream_width=256)
    costs = [estimated_batch_work(cfg, 1, t, 128) for t in (2048, 4096, 8192)]
    assert costs[0] < costs[1] < costs[2]
    assert estimated_batch_work(replace(cfg, aux_reconstruction=False), 1, 8192, 128) < costs[-1]
    table = np.zeros(24, dtype=DTYPE)
    table["n"] = 128
    table["w"] = 8192
    table["il"] = 900000
    table["t"] = [2048]*12 + [4096]*6 + [8192]*6
    block = np.arange(24)
    schedule = rank_offsets(table, block, 6, 4, config=cfg)
    assert sorted(schedule.ravel()) == list(range(24))
    for offsets in schedule:
        assert sorted(table["t"][offsets]) == [2048, 2048, 4096, 8192]
    table["w"] = table["t"]
    table["il"] = np.arange(24) + 800
    np.testing.assert_array_equal(schedule, rank_offsets(table, block, 6, 4, config=cfg))
    table["t"][2] = 0
    with pytest.raises(ValueError, match="retained rows"):
        rank_offsets(table, block, 6, 4, config=cfg)


def test_microbatches_avoid_cross_axis_padding():
    cfg = ModelConfig.fixture()
    table = np.zeros(24, dtype=DTYPE)
    table["n"] = [1,128]*12
    table["t"] = [8192,256]*12
    block = np.arange(24)
    offsets = rank_offsets(table, block, 6, 4, config=cfg, microbatch=2)
    assert sorted(offsets.ravel()) == list(range(24))
    for rank in offsets:
        np.testing.assert_array_equal(table["n"][rank[::2]], table["n"][rank[1::2]])
        assert sorted(table["n"][rank]) == [1,1,128,128]
    with pytest.raises(ValueError, match="microbatches"):
        rank_offsets(table, block, 6, 4, config=cfg, microbatch=3)
