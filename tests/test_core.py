"""Unit tests for the parts where a silent mistake would change the results.

Run with:  python -m pytest tests
"""

import numpy as np
import torch

from sos.perms import block_of_each_day, shuffle_windows


def make_numbered_windows(batch=8, days=63):
    """Windows where day d has features (d, 10 * d, 1), so we can see where each day went."""
    day = torch.arange(days, dtype=torch.float32)
    one_window = torch.stack([day, 10 * day, torch.ones(days)], dim=1)
    return one_window.repeat(batch, 1, 1)


# ---------------------------------------------------------------- shuffling the days

def test_blocks_are_counted_from_the_end():
    blocks = block_of_each_day(63)
    assert blocks[:21].tolist() == [0] * 21
    assert blocks[21:42].tolist() == [1] * 21
    assert blocks[42:].tolist() == [2] * 21


def test_a_whole_day_moves_together():
    windows = make_numbered_windows()
    for version in ["B", "D"]:
        shuffled = shuffle_windows(windows, version, np.random.default_rng(0))
        # the market feature is still 10 times the stock feature on every row
        assert torch.equal(shuffled[:, :, 1], 10 * shuffled[:, :, 0])
        # the same 63 days are there, just in another order
        assert torch.equal(shuffled[:, :, 0].sort(dim=1).values, windows[:, :, 0])


def test_version_b_keeps_each_day_in_its_block():
    windows = make_numbered_windows()
    shuffled = shuffle_windows(windows, "B", np.random.default_rng(1))
    day_numbers = shuffled[:, :, 0]
    for block in range(3):
        days_in_block = day_numbers[:, block * 21:(block + 1) * 21]
        assert days_in_block.min() >= block * 21
        assert days_in_block.max() < (block + 1) * 21
    assert not torch.equal(shuffled, windows)   # but the order did change


def test_version_a_is_unchanged():
    windows = make_numbered_windows()
    assert torch.equal(shuffle_windows(windows, "A"), windows)
