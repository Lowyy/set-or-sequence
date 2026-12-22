"""Unit tests for the parts where a silent mistake would change the results.

Run with:  python -m pytest tests
"""

import numpy as np
import pandas as pd
import pytest
import torch

from sos import losses, metrics
from sos.models import (QUANTILE_LEVELS, count_parameters, make_model,
                        raw_output_to_quantiles)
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


# ---------------------------------------------------------------- the networks

def random_inputs(batch=16, days=63, missing_share=0.1, seed=0):
    g = torch.Generator().manual_seed(seed)
    windows = torch.randn(batch, days, 3, generator=g)
    valid = (torch.rand(batch, days, generator=g) > missing_share).float()
    windows[:, :, 2] = valid
    windows[:, :, 0] = windows[:, :, 0] * valid    # missing returns are stored as 0
    statics = torch.randn(batch, 2, generator=g)
    return windows, statics


def test_deepsets_ignores_the_order_of_days():
    model = make_model("deepsets", 32, 2, "dist").eval()
    windows, statics = random_inputs()
    shuffled = shuffle_windows(windows, "D", np.random.default_rng(3))
    with torch.no_grad():
        assert torch.allclose(model(windows, statics), model(shuffled, statics), atol=1e-5)


def test_deepsets_ignores_missing_days():
    model = make_model("deepsets", 32, 2, "mean").eval()
    windows, statics = random_inputs()
    changed = windows.clone()
    missing = changed[:, :, 2] == 0
    changed[:, :, 0][missing] = 99.0     # absurd values on missing days
    changed[:, :, 1][missing] = -99.0
    with torch.no_grad():
        assert torch.allclose(model(windows, statics), model(changed, statics), atol=1e-6)


def test_lstm_sees_the_order_of_days():
    model = make_model("lstm", 32, 2, "dist").eval()
    windows, statics = random_inputs()
    shuffled = shuffle_windows(windows, "D", np.random.default_rng(3))
    with torch.no_grad():
        assert not torch.allclose(model(windows, statics), model(shuffled, statics))


def test_quantiles_never_cross():
    raw = 5 * torch.randn(1000, 11)
    q = raw_output_to_quantiles(raw)
    assert (q[:, 1:] >= q[:, :-1]).all()


def test_head_starts_at_the_training_quantiles():
    model = make_model("lstm", 32, 2, "dist")
    target = np.array([-3, -2.2, -1.7, -1.2, -0.6, 0.0, 0.6, 1.2, 1.7, 2.2, 3.0])
    model.head.start_from_data(target)
    with torch.no_grad():
        model.head.output_layer.weight.zero_()   # so the output is the bias alone
        windows, statics = random_inputs(batch=4)
        q = model(windows, statics)
    assert torch.allclose(q, torch.tensor(target, dtype=torch.float32).expand(4, 11), atol=1e-4)


def test_forget_gate_bias_is_one():
    model = make_model("lstm", 32, 2, "dist")
    H = 32
    total_bias = model.lstm.bias_ih_l0 + model.lstm.bias_hh_l0
    assert torch.all(total_bias[H:2 * H] == 1.0)
    assert torch.all(total_bias[:H] == 0.0)


@pytest.mark.parametrize("size", [32, 64])
@pytest.mark.parametrize("target", ["dist", "mean"])
def test_deepsets_has_about_as_many_parameters_as_the_lstm(size, target):
    lstm = count_parameters(make_model("lstm", size, 2, target))
    deepsets = count_parameters(make_model("deepsets", size, 2, target))
    assert abs(deepsets - lstm) / lstm < 0.05


def test_same_seed_gives_same_starting_weights():
    a = make_model("lstm", 32, 2, "dist", seed=7)
    b = make_model("lstm", 32, 2, "dist", seed=7)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


# ---------------------------------------------------------------- losses

def test_pinball_hand_example():
    # forecast 0 at every level, one outcome of -1% on one valid day, divisor 1
    q = torch.zeros(1, 11)
    y = torch.tensor([[-0.01]])
    valid = torch.tensor([[True]])
    per_level = losses.pinball_loss_per_level(q, y, valid, torch.ones(1))
    # outcome below the forecast: loss = (1 - tau) * 0.01
    expected = torch.tensor([(1 - t) * 0.01 for t in QUANTILE_LEVELS])
    assert torch.allclose(per_level[0], expected)


def test_loss_is_divided_by_volatility_exactly_once():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(32, 11, generator=g).sort(dim=1).values * 0.02
    y = torch.randn(32, 23, generator=g) * 0.02
    valid = torch.rand(32, 23, generator=g) > 0.1
    sigma = torch.rand(32, generator=g) * 0.03 + 0.005
    # dividing inside the loss ...
    divided = losses.pinball_loss(q, y, valid, sigma)
    # ... must equal the loss on standardised returns with no further division
    standardised = losses.pinball_loss(q / sigma[:, None], y / sigma[:, None], valid,
                                       torch.ones(32))
    assert torch.allclose(divided, standardised, atol=1e-6)


def test_missing_target_days_are_ignored():
    q = torch.zeros(1, 11)
    y_with_nan = torch.tensor([[0.01, float("nan"), -0.02]])
    valid = torch.tensor([[True, False, True]])
    y_two_days = torch.tensor([[0.01, -0.02]])
    valid_two = torch.tensor([[True, True]])
    a = losses.pinball_loss(q, y_with_nan, valid, torch.ones(1))
    b = losses.pinball_loss(q, y_two_days, valid_two, torch.ones(1))
    assert torch.isfinite(a).all()
    assert torch.allclose(a, b)


def test_level_weights():
    for w in [losses.equal_level_weights(), losses.trapezoid_level_weights()]:
        assert torch.isclose(w.sum(), torch.tensor(1.0))
        assert torch.allclose(w, w.flip(0))        # symmetric around the median
    assert losses.trapezoid_level_weights()[0] < 0.01


# ---------------------------------------------------------------- data and statistics

def test_holm_correction():
    adjusted = metrics.holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def test_newey_west_equals_plain_standard_error_without_lags():
    x = np.random.default_rng(0).standard_normal(500)
    plain = np.std(x) / np.sqrt(len(x))
    assert np.isclose(metrics.newey_west_standard_error(x, lags=0), plain)


# ---------------------------------------------------------------- checks asked before tuning

def test_static_mlp_ignores_the_window():
    windows, statics = random_inputs()
    statics = torch.randn(16, 15)
    model = make_model("static", 0, 15, "dist")
    with torch.no_grad():
        assert torch.equal(model(windows, statics), model(torch.randn_like(windows), statics))


# ---------------------------------------------------------------- rank IC (mean target)

def test_rank_ic_is_one_for_a_perfect_ranking_and_minus_one_for_the_reverse():
    rng = np.random.default_rng(0)
    realised = rng.normal(size=300)
    months = np.repeat([1, 2, 3], 100)
    assert np.allclose(metrics.rank_ic_by_month(2 * realised + 1, realised, months), 1.0)
    assert np.allclose(metrics.rank_ic_by_month(-realised, realised, months), -1.0)
    # only the order matters, not the size of the forecasts
    assert np.allclose(metrics.rank_ic_by_month(0.001 * realised ** 3, realised, months), 1.0)


def test_rank_ic_matches_scipy_spearman_with_ties():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    realised = rng.normal(size=200)
    forecast = np.round(realised + rng.normal(size=200), 0)      # many tied forecasts
    months = np.repeat([1, 2], 100)
    ic = metrics.rank_ic_by_month(forecast, realised, months)
    for month, rows in [(1, slice(0, 100)), (2, slice(100, 200))]:
        assert np.isclose(ic[month], spearmanr(forecast[rows], realised[rows])[0])


def test_constant_forecast_has_undefined_ic_not_zero():
    rng = np.random.default_rng(2)
    realised = rng.normal(size=300)
    months = np.repeat([1, 2, 3], 100)
    ic = metrics.rank_ic_by_month(np.zeros(300), realised, months)
    assert ic.isna().all()
    summary = metrics.summarise_rank_ic(ic)
    assert summary["months"] == 0 and summary["months_undefined"] == 3
    assert np.isnan(summary["mean_ic"])


def test_rank_ic_refuses_missing_values():
    with pytest.raises(ValueError):
        metrics.rank_ic_by_month(np.array([0.1, np.nan, 0.3]), np.array([1.0, 2.0, 3.0]),
                                 np.array([1, 1, 1]))


def test_rank_ic_summary():
    ic = pd.Series([0.1, 0.0, 0.2, -0.1, 0.3])
    summary = metrics.summarise_rank_ic(ic, bootstrap=False)
    assert np.isclose(summary["mean_ic"], 0.1)
    assert np.isclose(summary["icir"], 0.1 / ic.std(ddof=1))
    assert np.isclose(summary["share_positive"], 3 / 5)


def test_paired_ic_difference_uses_months_where_both_are_defined():
    restricted = pd.Series({1: 0.01, 2: 0.02, 3: np.nan, 4: 0.00})
    richer = pd.Series({1: 0.05, 2: 0.03, 3: 0.10, 4: 0.04})
    result = metrics.compare_rank_ic(restricted, richer, bootstrap=False)
    assert result["months"] == 3                       # month 3 is left out
    assert np.isclose(result["mean_difference"], (0.04 + 0.01 + 0.04) / 3)
    assert result["share_positive"] == 1.0
