"""Shuffling the days of a window: this is how the versions A, B and D are made.

Every window is a tensor of shape (batch, L, features):
    batch     number of stock-months in the batch
    L         number of days in the window (63)
    features  what we know about each day: (stock return, market return, valid flag)

The versions only differ in the order of the days:
    A  chronological: we do not touch the order
    B  we shuffle the days inside each block of 21 days, but the blocks stay where they are,
       so the model still knows which block each day belongs to (the blocks are counted back
       from the forecast date, so they are not calendar months)
    D  we shuffle all 63 days, so the model only sees which returns happened

Important: we always move a whole day (one row), never a single feature. The stock return of
a day stays next to the market return of the same day.

Each window in a batch gets its own random shuffle, and during training a new shuffle is drawn
every time the window is seen. The random numbers come from a numpy Generator
(np.random.default_rng(seed)), so a run can be repeated exactly.

Drafted with the help of Claude Code.
"""

import numpy as np
import torch

BLOCK_LENGTH = 21  # one block is roughly one trading month


def block_of_each_day(window_length, block_length=BLOCK_LENGTH):
    """Return a tensor saying which block each day of the window belongs to.

    Blocks are counted back from the forecast date, so the last 21 days are always the most
    recent block. Example with window_length = 63:
        days  0 .. 20  -> block 0 (oldest month)
        days 21 .. 41  -> block 1
        days 42 .. 62  -> block 2 (most recent month)
    """
    blocks = []
    for day in range(window_length):
        days_before_the_end = window_length - 1 - day
        blocks_back = days_before_the_end // block_length   # 0 for the most recent block
        blocks.append(blocks_back)
    number_of_blocks = max(blocks) + 1
    # turn "blocks back from the end" into "block number from the start"
    block_numbers = [number_of_blocks - 1 - b for b in blocks]
    return torch.tensor(block_numbers)


def make_shuffle_order(batch_size, window_length, version, generator=None):
    """Return, for every window in the batch, the new order of its days.

    The result has shape (batch_size, window_length). Row i is a list of day positions:
    the first entry says which old day becomes the new first day, and so on.

    How it works: we give every day a random number and sort the days by that number.
    Sorting by random numbers gives a random order.
    For version B we add the block number to the random number first. A random number is
    between 0 and 1, so a day in block 0 gets a key between 0 and 1, a day in block 1 a key
    between 1 and 2, and so on. After sorting, every day stays in its own block, and only
    the order inside the block is random.
    """
    if version == "A":
        # nothing to shuffle: the order is 0, 1, 2, ..., L-1 for every window
        same_order = torch.arange(window_length)
        return same_order.repeat(batch_size, 1)

    # We draw the random numbers and sort them with numpy rather than torch: on this laptop
    # torch.argsort takes about 94 ms per batch and numpy about 5 ms, for the same result.
    if generator is None:
        generator = np.random.default_rng()
    random_keys = generator.random((batch_size, window_length))

    if version == "B":
        blocks = block_of_each_day(window_length).numpy()
        random_keys = random_keys + blocks   # each day keeps a key inside its own block
    elif version != "D":
        raise ValueError(f"Unknown version {version!r}, expected 'A', 'B' or 'D'")

    new_order = np.argsort(random_keys, axis=1)
    return torch.from_numpy(new_order)


def reorder_days(windows, new_order):
    """Put the days of each window in the order given by `new_order`.

    windows    tensor (batch, L, features)
    new_order  tensor (batch, L), from make_shuffle_order

    torch.gather picks, for each window, the rows listed in new_order. We repeat the order
    for every feature so that a whole row (stock, market, valid) moves together.
    """
    number_of_features = windows.shape[2]
    order_for_every_feature = new_order.unsqueeze(2).repeat(1, 1, number_of_features)
    order_for_every_feature = order_for_every_feature.to(windows.device)
    return torch.gather(windows, dim=1, index=order_for_every_feature)


def shuffle_windows(windows, version, generator=None):
    """Shuffle a batch of windows for version A, B or D (A returns the windows unchanged)."""
    if version == "A":
        return windows
    batch_size = windows.shape[0]
    window_length = windows.shape[1]
    new_order = make_shuffle_order(batch_size, window_length, version, generator)
    return reorder_days(windows, new_order)
