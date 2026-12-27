"""Unit tests for the parts where a silent mistake would change the results.

Run with:  python -m pytest tests

Drafted with the help of Claude Code.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from sos import features, losses, metrics
from sos.config import Config
from sos.models import (QUANTILE_LEVELS, count_parameters, make_model,
                        raw_output_to_quantiles)
from sos.perms import block_of_each_day, shuffle_windows
from sos.windows import build_panel, load_panel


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

def test_target_year_is_the_month_after_the_forecast():
    # forecast made at the end of Nov 1990 -> target Dec 1990 (outside 1991-1995)
    # end of Dec 1990 -> Jan 1991 (inside), end of Nov 1995 -> Dec 1995 (inside),
    # end of Dec 1995 -> Jan 1996 (outside)
    dates = ["1990-11-30", "1990-12-31", "1995-11-30", "1995-12-29"]
    meta = pd.DataFrame({"date": pd.to_datetime(dates)})
    assert features.rows_between(meta, 1991, 1995).tolist() == [1, 2]


def test_equal_number_of_rows_per_month():
    meta = pd.DataFrame({"month": np.repeat([0, 1, 2], [50, 80, 30])})
    rows = features.sample_equal_per_month(meta, np.arange(160), total=60)
    counts = np.bincount(meta["month"].to_numpy()[rows])
    assert counts.tolist() == [20, 20, 20]


def test_holm_correction():
    adjusted = metrics.holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def test_newey_west_equals_plain_standard_error_without_lags():
    x = np.random.default_rng(0).standard_normal(500)
    plain = np.std(x) / np.sqrt(len(x))
    assert np.isclose(metrics.newey_west_standard_error(x, lags=0), plain)


# ---------------------------------------------------------------- checks asked before tuning

def small_panel(world="iid", n_stocks=60, n_months=12, seed=0):
    from sos.sim import simulate_panel
    return simulate_panel(world, n_stocks=n_stocks, n_months=n_months, seed=seed)


def test_s21_never_sees_the_42_older_days():
    """Change the 42 oldest days of every window: nothing the 21-day model reads may move."""
    panel = small_panel()
    rows = np.arange(len(panel["meta"]))
    scales = features.fit_scales(panel, rows)
    before = features.prepare(panel, rows, scales, window_length=21)

    changed = dict(panel)
    X = np.array(panel["X"])
    X[:, :42] = 5 * X[:, :42] + 0.01                  # very different older days
    X[::7, 3] = np.nan                                # and some missing older days
    changed["X"] = X
    market = np.array(panel["mkt_win"])
    market[:, :42] = -market[:, :42]
    changed["mkt_win"] = market
    changed_scales = features.fit_scales(changed, rows)
    after = features.prepare(changed, rows, changed_scales, window_length=21)

    # the scaling numbers of the 21-day model only use the last 21 days
    assert changed_scales.vol_floor[21] == scales.vol_floor[21]
    assert changed_scales.log_vol_mean[21] == scales.log_vol_mean[21]
    assert changed_scales.zero_share_mean[21] == scales.zero_share_mean[21]
    # (the market scale is one constant for all models; here we flipped signs, so it is
    # unchanged, but in general it is a training-sample number, not a per-window input)
    for key in ["windows", "statics", "out_scale", "mean_scale"]:
        assert torch.equal(before[key], after[key]), key

    # and so the forecasts are identical
    model = make_model("deepsets", 32, before["statics"].shape[1], "dist", seed=1)
    with torch.no_grad():
        assert torch.equal(model(before["windows"], before["statics"]),
                           model(after["windows"], after["statics"]))


def test_s21_is_scored_with_the_63_day_divisor():
    panel = small_panel()
    rows = np.arange(len(panel["meta"]))
    scales = features.fit_scales(panel, rows)
    short = features.prepare(panel, rows, scales, window_length=21)
    full = features.prepare(panel, rows, scales, window_length=63)
    assert torch.equal(short["loss_divisor"], full["loss_divisor"])
    assert not torch.equal(short["out_scale"], full["out_scale"])


def test_raw_pinball_is_the_scaled_one_times_the_divisor():
    from sos import train
    panel = small_panel()
    rows = np.arange(len(panel["meta"]))
    data = features.prepare(panel, rows, features.fit_scales(panel, rows))
    forecasts = np.sort(np.random.default_rng(0).normal(0, 0.02, (len(rows), 11)), axis=1)
    scaled = train.score(forecasts, data, "dist")
    raw = train.score(forecasts, data, "dist", divide_by_volatility=False)
    assert np.allclose(raw, scaled * data["loss_divisor"].numpy(), rtol=1e-5)


def test_missing_day_is_all_zero_and_counted():
    panel = small_panel()
    X = np.array(panel["X"])
    X[0, 50] = np.nan
    X[0, 10] = np.nan
    panel = dict(panel, X=X)
    rows = np.arange(len(panel["meta"]))
    data = features.prepare(panel, rows, features.fit_scales(panel, rows))
    assert torch.equal(data["windows"][0, 50], torch.zeros(3))   # stock, market, flag
    assert data["statics"][0, 3] == 2                            # number of missing days
    assert data["statics"][1, 3] == 0


def test_lstm_d_and_deepsets_see_the_same_days():
    """After removing the missing days, a shuffled window holds exactly the same day-rows
    that DeepSets pools; the missing days are identical (0, 0, 0) rows, so the only thing
    they tell either model is how many there are (also given as a static)."""
    panel = small_panel()
    X = np.array(panel["X"])
    X[0, [5, 40, 61]] = np.nan
    panel = dict(panel, X=X)
    rows = np.arange(len(panel["meta"]))
    window = features.prepare(panel, rows, features.fit_scales(panel, rows))["windows"][:1]
    shuffled = shuffle_windows(window, "D", np.random.default_rng(3))
    valid_rows = lambda w: w[0][w[0, :, 2] > 0.5]
    sort_rows = lambda r: r[torch.argsort(r[:, 0])]
    assert torch.equal(sort_rows(valid_rows(window)), sort_rows(valid_rows(shuffled)))
    missing = shuffled[0][shuffled[0, :, 2] < 0.5]
    assert missing.shape[0] == 3 and torch.all(missing == 0)


def test_zero_return_share():
    returns = np.array([[0.0, 0.01, np.nan, 0.0], [0.01, 0.02, 0.03, -0.01]])
    assert np.allclose(features.zero_return_share(returns), [2 / 3, 0.0])


def test_validation_shuffle_is_the_same_every_time():
    from sos import train
    panel = small_panel()
    rows = np.arange(len(panel["meta"]))
    data = features.prepare(panel, rows, features.fit_scales(panel, rows))
    n_static = data["statics"].shape[1]
    first = make_model("lstm", 32, n_static, "dist", seed=1)
    second = make_model("lstm", 32, n_static, "dist", seed=2)
    for version in ["B", "D"]:
        a = train.validation_loss(first, data, version, "dist")
        train.validation_loss(second, data, version, "dist")      # another candidate in between
        b = train.validation_loss(first, data, version, "dist")
        assert a == b
    # and the shuffle itself does not depend on the model: the same seed gives the same order
    from sos.perms import make_shuffle_order
    seed = train.VALIDATION_SHUFFLE_SEED
    assert torch.equal(make_shuffle_order(100, 63, "D", np.random.default_rng(seed)),
                       make_shuffle_order(100, 63, "D", np.random.default_rng(seed)))


def test_mean_forecast_uses_one_common_scale():
    from sos import train
    panel = small_panel()
    rows = np.arange(len(panel["meta"]))
    scales = features.fit_scales(panel, rows)
    data = features.prepare(panel, rows, scales)
    assert torch.all(data["mean_scale"] == data["mean_scale"][0])
    assert np.isclose(scales.mean_scale, panel["meta"]["y_month_xs"].std(ddof=0))
    output = torch.ones(len(rows))
    forecast = train.forecasts_in_returns(output, data, "mean")
    assert torch.allclose(forecast, torch.full_like(forecast, scales.mean_scale))
    # and the target is the raw relative return (no winsorising)
    assert np.allclose(data["relative_return"].numpy(),
                       panel["meta"]["y_month_xs"].to_numpy(), atol=1e-7)


def test_static_mlp_ignores_the_window():
    windows, statics = random_inputs()
    statics = torch.randn(16, 15)
    model = make_model("static", 0, 15, "dist")
    with torch.no_grad():
        assert torch.equal(model(windows, statics), model(torch.randn_like(windows), statics))


def test_each_version_keeps_its_own_number_of_epochs():
    from sos.experiments import choose_settings
    rows = []
    for size in [32, 64]:
        for lr in [3e-4, 1e-3]:
            for version, epoch in zip(["A", "B", "D", "S"], [9, 6, 4, 12]):
                loss = 1.0 + (0.01 if size == 64 else 0) + (0.001 if lr == 3e-4 else 0)
                rows.append({"target": "dist", "version": version, "size": size,
                             "learning_rate": lr, "val_loss": loss, "best_epoch": epoch})
    rows.append({"target": "dist", "version": "M", "size": 0, "learning_rate": 1e-3,
                 "val_loss": 0.5, "best_epoch": 3})       # the static MLP must be ignored
    chosen = choose_settings(pd.DataFrame(rows), "dist")
    assert chosen["size"] == 32 and chosen["lstm_learning_rate"] == 1e-3
    assert chosen["epochs"] == {"A": 9, "B": 6, "D": 4, "S": 12}


def test_sorted_benchmark_ignores_the_order_of_days_even_with_ties():
    """The sorted benchmarks must see only the set of days. Many stock returns are tied
    (zero-return days), and the market returns of tied days must not give their order away."""
    from sos.benchmarks import flat_features, sort_days_by_stock_return
    rng = np.random.default_rng(0)
    n, days = 16, 63
    stock = rng.choice([-0.5, 0.0, 0.0, 0.0, 0.5, 1.0], size=(n, days))  # lots of ties
    market = rng.normal(size=(n, days))
    valid = np.ones((n, days))
    valid[:, 5] = 0                                    # one missing day: (0, 0, 0)
    stock[:, 5], market[:, 5] = 0.0, 0.0
    windows = torch.tensor(np.stack([stock, market, valid], axis=2), dtype=torch.float32)

    shuffled = shuffle_windows(windows, "D", np.random.default_rng(1))
    assert not torch.equal(shuffled, windows)
    assert torch.equal(sort_days_by_stock_return(shuffled), sort_days_by_stock_return(windows))

    data = {"windows": windows, "statics": torch.zeros(n, 15)}
    data_shuffled = {"windows": shuffled, "statics": torch.zeros(n, 15)}
    assert np.array_equal(flat_features(data, sorted_days=True),
                          flat_features(data_shuffled, sorted_days=True))


def test_independent_world_has_no_order():
    """In the 'iid' world, neither the stock's own returns nor the market returns depend on
    the past: no autocorrelation in returns or in squared returns (volatility clustering),
    and the same average size of move at every position of the window."""
    from sos.sim import DAYS_PER_MONTH, simulate_own_returns
    rng = np.random.default_rng(0)
    n_stocks, n_days = 400, 2000
    stock_vol = np.exp(np.log(0.02) + 0.35 * rng.standard_normal(n_stocks))
    own = simulate_own_returns("iid", n_stocks, n_days, stock_vol, rng) / stock_vol

    def lag_one_correlation(x):
        x = x - x.mean(axis=0)
        return float((x[1:] * x[:-1]).sum() / (x ** 2).sum())

    assert abs(lag_one_correlation(own)) < 0.01
    assert abs(lag_one_correlation(own ** 2)) < 0.01
    # the average squared move is the same at every day of the month
    by_day = (own[:n_days // DAYS_PER_MONTH * DAYS_PER_MONTH] ** 2).reshape(
        -1, DAYS_PER_MONTH, n_stocks).mean(axis=(0, 2))
    assert by_day.max() / by_day.min() < 1.15

    # the market of the simulated panel: also no autocorrelation in level or square
    panel = small_panel(n_stocks=5, n_months=600)
    market = panel["mkt_win"][:, -DAYS_PER_MONTH:].reshape(-1, 1) / 0.01
    assert abs(lag_one_correlation(market)) < 0.03
    assert abs(lag_one_correlation(market ** 2)) < 0.03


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


# ---------------------------------------------------------------- building the panel

FAKE_DAYS = pd.bdate_range("2020-01-01", "2020-06-30").to_numpy().astype("datetime64[D]")


def make_fake_cache(folder, ret, rng):
    """A tiny data cache for build_panel: 20 stocks on the business days of Jan-Jun 2020,
    every stock eligible at every month-end. ret: (days, 20) daily returns, NaN = missing.
    Returns the Config and the universe table (written by the caller, in any order)."""
    permnos = np.arange(10001, 10021)
    daily = folder / "daily"
    daily.mkdir(exist_ok=True)
    np.save(daily / "days.npy", FAKE_DAYS)
    np.save(daily / "permnos.npy", permnos)
    np.save(daily / "ret.npy", ret.astype(np.float32))
    np.save(daily / "mkt.npy", rng.normal(0, 0.01, len(FAKE_DAYS)).astype(np.float32))
    np.save(daily / "rf.npy", np.zeros(len(FAKE_DAYS), dtype=np.float32))
    pd.DataFrame({"stock": [0], "day": [0], "ret_present": [True]}).to_parquet(
        daily / "delist.parquet")
    pd.DataFrame({"day": [0]}).to_parquet(daily / "month_end.parquet")

    dates = pd.Series(FAKE_DAYS.astype("datetime64[ns]"))
    month_ends = dates.groupby(dates.dt.to_period("M")).idxmax()
    caps = rng.uniform(1e8, 1e9, 20)
    universe = pd.concat([
        pd.DataFrame({"day": t, "stock": np.arange(20), "permno": permnos, "prc": 20.0,
                      "cap": caps, "exch": "N", "eligible": True})
        for t in month_ends
    ])
    cfg = Config(crsp_daily=None, ff_daily=None, cache=folder, sources={})
    return cfg, universe


def test_size_percentile_does_not_use_next_month(tmp_path):
    """Stock 0 has no return at all in April, so it is dropped from the March month-end
    (no target). That is a future outcome: it must not change the size percentile of the
    other stocks at the end of March, which is known before April starts."""
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.02, (len(FAKE_DAYS), 20))
    april = (FAKE_DAYS >= np.datetime64("2020-04-01")) & (FAKE_DAYS <= np.datetime64("2020-04-30"))
    ret_gap = ret.copy()
    ret_gap[april, 0] = np.nan

    size_at_march_end = []
    for returns, folder in [(ret, tmp_path / "full"), (ret_gap, tmp_path / "gap")]:
        folder.mkdir()
        cfg, universe = make_fake_cache(folder, returns, np.random.default_rng(1))
        universe.to_parquet(folder / "universe.parquet")
        build_panel(cfg, first_month="2020-01")
        meta = load_panel(cfg)["meta"]
        march = meta[pd.to_datetime(meta["date"]).dt.month == 3]
        size_at_march_end.append(march.set_index("permno")["size_pct"])

    with_stock_0, without_stock_0 = size_at_march_end
    assert 10001 in with_stock_0.index and 10001 not in without_stock_0.index
    pd.testing.assert_series_equal(with_stock_0.drop(10001), without_stock_0)


def test_panel_does_not_depend_on_the_order_of_the_universe(tmp_path):
    """The database can return the universe in any order. The panel must stay the same."""
    rng = np.random.default_rng(0)
    cfg, universe = make_fake_cache(tmp_path, rng.normal(0, 0.02, (len(FAKE_DAYS), 20)), rng)

    panels = []
    for seed in [1, 2]:
        universe.sample(frac=1, random_state=seed).to_parquet(tmp_path / "universe.parquet")
        build_panel(cfg, first_month="2020-01")
        panel = load_panel(cfg)
        panels.append((panel["meta"], np.array(panel["X"]), np.array(panel["Y_next"])))
        del panel    # closes the files, so the second build can write them again

    (meta_1, X_1, Y_1), (meta_2, X_2, Y_2) = panels
    assert len(meta_1) > 0
    pd.testing.assert_frame_equal(meta_1, meta_2)
    assert np.array_equal(X_1, X_2)
    assert np.array_equal(Y_1, Y_2, equal_nan=True)


# ---------------------------------------------------------------- walk-forward

def test_training_labels_must_be_known_at_the_first_forecast_date():
    from sos.walkforward import check_labels_are_known
    meta = pd.DataFrame({"date": pd.to_datetime(["1995-10-31", "1995-11-30", "1995-12-29",
                                                 "1996-01-31"])})
    # targets November and December 1995, first forecast at the end of December 1995: fine
    check_labels_are_known(meta, np.array([0, 1]), np.array([2, 3]))
    # a training row whose target is January 1996 is not known yet at the end of December
    with pytest.raises(ValueError):
        check_labels_are_known(meta, np.array([0, 1, 2]), np.array([2, 3]))


def test_block_training_window_stops_before_the_block():
    from sos.walkforward import FROZEN, block_sample
    dates = pd.date_range("1990-01-31", "1999-12-31", freq="ME")
    meta = pd.DataFrame({"date": np.repeat(dates, 5),
                         "month": np.repeat(np.arange(len(dates)), 5)})
    candidates, sample = block_sample(meta, FROZEN, 1996)
    target_year = (meta["date"] + pd.offsets.MonthBegin(1)).dt.year.to_numpy()
    assert target_year[candidates].max() == 1995
    assert set(sample) <= set(candidates)


def test_walkforward_folder_refuses_other_settings_or_data(tmp_path):
    from sos import walkforward
    rng = np.random.default_rng(0)
    cfg, universe = make_fake_cache(tmp_path, rng.normal(0, 0.02, (len(FAKE_DAYS), 20)), rng)
    universe.to_parquet(tmp_path / "universe.parquet")
    build_panel(cfg, first_month="2020-01")
    panel = load_panel(cfg)

    settings = walkforward.dry_run_settings()
    walkforward.open_run_folder(cfg, panel, "check", settings)
    walkforward.open_run_folder(cfg, panel, "check", settings)    # same settings: accepted
    other = walkforward.dry_run_settings()
    other["seeds"] = [1]
    with pytest.raises(SystemExit):
        walkforward.open_run_folder(cfg, panel, "check", other)
    del panel

    # another data build (different returns) must be refused too
    make_fake_cache(tmp_path, rng.normal(0, 0.02, (len(FAKE_DAYS), 20)), rng)
    build_panel(cfg, first_month="2020-01")
    with pytest.raises(SystemExit):
        walkforward.open_run_folder(cfg, load_panel(cfg), "check", settings)


def test_frozen_settings_list_what_is_still_undecided():
    from sos.walkforward import dry_run_settings, undecided
    assert undecided({"a": 1, "b": [2, None], "c": {"d": None}}) == ["/b/1", "/c/d"]
    assert undecided(dry_run_settings()) == []


# ---------------------------------------------------------------- value at risk and deciles

def test_hit_rate_is_the_average_of_the_monthly_rates():
    from sos.backtests import hit_rate_table
    # 24 months with one stock each (the bootstrap needs more months than its 12-month block).
    # Even months: 20 valid days, 2 below the 5% quantile (10%). Odd months: 10 days, none (0%).
    months = np.arange(24)
    even = months % 2 == 0
    q = np.zeros((24, len(QUANTILE_LEVELS)))
    next_days = np.ones((24, 23))
    next_days[even, :2] = -1.0
    valid = np.zeros((24, 23), dtype=bool)
    valid[even, :20] = True
    valid[~even, :10] = True
    table = hit_rate_table(q, next_days, valid, months).set_index("level")
    # pooled over days it would be 24 / 360; each month counts the same, so it is 5%
    assert table.loc[0.05, "hit rate"] == pytest.approx(0.05)


def test_decile_long_short_by_hand():
    from sos.backtests import decile_portfolios
    forecast = np.arange(20.0)
    realised = forecast / 100
    cap = np.ones(20)
    cap[19] = 3.0
    months = np.zeros(20, dtype=int)
    equal, _ = decile_portfolios(forecast, realised, months, cap, "equal")
    # top decile: stocks 18 and 19 (0.185 on average), bottom decile: stocks 0 and 1 (0.005)
    assert equal.loc[0, "long_short"] == pytest.approx(0.18)
    value, _ = decile_portfolios(forecast, realised, months, cap, "value")
    assert value.loc[0, "long"] == pytest.approx((0.18 * 1 + 0.19 * 3) / 4)


def test_turnover_is_the_share_of_each_leg_replaced():
    from sos.backtests import decile_portfolios, turnover
    # 10 stocks, so each decile holds one stock. The top stock changes, the bottom one does not.
    permno = np.concatenate([np.arange(10), np.arange(10)])
    forecast = np.concatenate([np.arange(10.0), [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]])
    months = np.repeat([0, 1], 10)
    _, weights = decile_portfolios(forecast, np.zeros(20), months, np.ones(20), "equal")
    assert turnover(weights, permno) == pytest.approx(1.0)


def test_costs_use_two_dollars_traded_per_unit_of_turnover():
    from sos.backtests import summary
    out = summary(np.array([0.01, 0.02, 0.03]), cost_per_dollar=0.001, monthly_turnover=1.0)
    assert out["mean_monthly_after_costs"] == pytest.approx(0.02 - 0.002)


def test_factor_alpha_recovers_a_known_intercept():
    from sos.backtests import factor_alpha
    rng = np.random.default_rng(0)
    factors = pd.DataFrame(rng.normal(0, 0.04, (120, 6)),
                           columns=["mkt_rf", "smb", "hml", "rmw", "cma", "mom"])
    portfolio = 0.01 + 0.5 * factors["mkt_rf"] - 0.3 * factors["mom"]
    assert factor_alpha(portfolio, factors)["alpha_monthly"] == pytest.approx(0.01)


# ---------------------------------------------------------------- test-period diagnostics

def test_diagnostics_refuse_forecasts_in_another_order():
    from sos.diagnostics import check_alignment
    meta = pd.DataFrame({"permno": [10, 11, 12, 13], "month": [0, 0, 1, 1]})
    rows = np.arange(4)
    saved = {"rows": rows, "permno": np.array([10, 11, 12, 13]), "month": np.array([0, 0, 1, 1])}
    check_alignment(saved, rows, meta, "mean")                 # same order: accepted
    swapped = dict(saved, permno=np.array([11, 10, 12, 13]))
    with pytest.raises(SystemExit):
        check_alignment(swapped, rows, meta, "mean")


def test_level_groups_cover_every_level_once():
    from sos.diagnostics import LEVEL_GROUPS, losses_by_group
    per_level = np.random.default_rng(0).uniform(size=(5, len(QUANTILE_LEVELS)))
    groups = losses_by_group(per_level)
    # weighted by their number of levels, the groups give back the average over the 11 levels
    combined = sum(len(LEVEL_GROUPS[g]) * groups[g] for g in groups) / len(QUANTILE_LEVELS)
    assert np.allclose(combined, per_level.mean(axis=1))
    assert sorted(sum(LEVEL_GROUPS.values(), [])) == QUANTILE_LEVELS


def test_risk_terciles_split_every_month_in_three():
    from sos.backtests import predicted_risk_terciles
    q = np.zeros((12, len(QUANTILE_LEVELS)))
    q[:, QUANTILE_LEVELS.index(0.95)] = np.tile(np.arange(6.0), 2)    # interval widths 0 to 5
    terciles = predicted_risk_terciles(q, months=np.repeat([0, 1], 6))
    expected = ["low risk"] * 2 + ["middle"] * 2 + ["high risk"] * 2
    assert list(terciles.iloc[:6]) == expected
    assert list(terciles.iloc[6:]) == expected


def test_skip_a_day_drops_the_first_return_and_keeps_the_delisting():
    from sos.diagnostics import skip_first_day
    nan = np.nan
    days = np.array([[0.10, 0.01, 0.02],      # normal stock
                     [nan, 0.05, 0.03],       # no trade on day 1: its first return covers it
                     [0.01, -0.50, nan],      # delists on day 2 (delisting return on that day)
                     [-0.30, nan, nan]])      # delists on day 1: nothing left to hold
    valid = np.isfinite(days)
    out = skip_first_day(np.where(valid, days, 0.0), valid)
    assert out[0] == pytest.approx(1.01 * 1.02 - 1)
    assert out[1] == pytest.approx(0.03)
    assert out[2] == pytest.approx(-0.50)
    assert np.isnan(out[3])


def test_gains_by_block_and_share_of_months_won():
    from sos.diagnostics import gains_by_block
    # A beats D by 0.01 in every month of the first block and loses by 0.01 in the second
    months = pd.DataFrame({"block": ["1996-2000"] * 12 + ["2001-2005"] * 12})
    wiggle = np.tile([-0.001, 0.001], 6)
    losses = pd.DataFrame({"dist D": np.ones(24),
                           "dist A": np.r_[0.99 + wiggle, 1.01 + wiggle]})
    table = gains_by_block(losses, months, [("dist", "A", "D")]).set_index("block")
    assert table.loc["1996-2000", "richer_wins"] == 1.0
    assert table.loc["2001-2005", "richer_wins"] == 0.0
    assert table.loc["1996-2000", "gain_pct"] == pytest.approx(1.0)
    assert table.loc["all", "gain_pct"] == pytest.approx(0.0, abs=1e-12)
