"""From the panel of windows to the tensors the networks read.

For every stock-month we build:
    windows      (L, 3)  each day: stock return / volatility, market return / market scale,
                         and a flag that is 1 if the stock has a return that day, 0 if missing.
                         On a missing day all three numbers are 0 (see "missing days" below).
    statics      (15,)   size percentile (centred), log volatility (standardised), the share
                         of zero-return days (standardised), the number of missing days, and
                         the 11 empirical quantiles of the window's scaled returns
    out_scale    number  the quantile forecast of the network is multiplied by this
                         (the window's volatility)
    mean_scale   number  the mean forecast of the network is multiplied by this: one number
                         for everybody, the standard deviation of the training target
    loss_divisor number  the pinball loss is divided by this, once (the 63-day volatility)
    next-month targets: the daily returns (for the distribution) and the relative monthly
                         return (for the mean, not winsorised)

Volatility = sample standard deviation of the valid returns in the window, with a floor.
The floor is the 1st percentile of the training windows' volatility. Without it, a window of
stale prices (almost all zero returns) would have a tiny volatility and a huge weight.

Why the window's own quantiles are an input: in the simulation check with independent returns
(where order carries no information), the chronological LSTM did worse than the shuffled one.
An LSTM read in order leans on the most recent days and estimates the window's overall
distribution less well. The quantiles ignore order, so giving them to every version leaks no
order information; it lets each network start from the same order-free summary. It halved the
gap in that simulation.

Why the share of zero-return days: a stock that often does not move is illiquid (stale
prices), and its next-month distribution has a spike at zero. The share ignores order too.

Missing days. A window may have up to 3 missing days (the panel keeps windows with at least
60 valid days out of 63; 1.2% of training windows have one or more). DeepSets ignores missing
days completely. To give the LSTM exactly the same information, a missing day is entered as
(0, 0, 0): no stock return, no market return, flag 0. And both networks get the number of
missing days as a static input. After that, the only difference is that the LSTM in version A
knows WHERE in the window the missing days are (and B knows in which 21-day block). That is part of
"order", like the position of any other day.

Everything that is "learned" from data (the floor, the market scale, the means and standard
deviations used to standardise, the mean-forecast scale) is computed on training rows only,
never on validation or test.

Drafted with the help of Claude Code.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .models import QUANTILE_LEVELS


def window_volatility(stock_returns):
    """Sample standard deviation (ddof=1) of each row, ignoring missing days (NaN)."""
    return np.nanstd(stock_returns, axis=1, ddof=1)


def zero_return_share(stock_returns):
    """Share of the valid days on which the return is exactly zero (the price did not move)."""
    valid = np.isfinite(stock_returns)
    return (stock_returns == 0).sum(axis=1) / valid.sum(axis=1)


@dataclass
class Scales:
    """Numbers estimated on the training rows and reused for validation and test."""
    vol_floor: dict          # {63: floor, 21: floor}, one per window length
    log_vol_mean: dict       # {63: ..., 21: ...}
    log_vol_std: dict
    zero_share_mean: dict    # {63: ..., 21: ...}
    zero_share_std: dict
    market_scale: float      # root mean square of the daily market return in training
    mean_scale: float        # standard deviation of the relative return in training


def fit_scales(panel, training_rows, window_lengths=(63, 21)):
    """Estimate the scaling numbers from the training rows only."""
    meta = panel["meta"]
    stock_windows = np.asarray(panel["X"][training_rows])

    vol_floor, log_vol_mean, log_vol_std = {}, {}, {}
    zero_share_mean, zero_share_std = {}, {}
    for L in window_lengths:
        # only the last L days: the 21-day model must never depend on the 42 older days
        last_days = stock_windows[:, -L:]
        sigma = window_volatility(last_days)
        floor = float(np.nanpercentile(sigma, 1))
        sigma_with_floor = np.maximum(sigma, floor)
        vol_floor[L] = floor
        log_vol_mean[L] = float(np.mean(np.log(sigma_with_floor)))
        log_vol_std[L] = float(np.std(np.log(sigma_with_floor)))

        zero_share = zero_return_share(last_days)
        zero_share_mean[L] = float(np.mean(zero_share))
        zero_share_std[L] = float(np.std(zero_share))
        if zero_share_std[L] == 0:
            # simulated returns are never exactly zero; avoid dividing by zero
            zero_share_std[L] = 1.0

    training_months = np.unique(meta["month"].to_numpy()[training_rows])
    market_days = panel["mkt_win"][training_months]
    market_scale = float(np.sqrt(np.mean(market_days ** 2)))

    # One common scale for the mean forecast (the same number for every stock-month)
    mean_scale = float(np.std(meta["y_month_xs"].to_numpy()[training_rows]))

    return Scales(vol_floor, log_vol_mean, log_vol_std, zero_share_mean, zero_share_std,
                  market_scale, mean_scale)


def winsorise_by_month(values, months, low=0.01, high=0.99):
    """Clip each month's values to that month's 1st and 99th percentiles."""
    s = pd.Series(values)
    lower = s.groupby(months).transform(lambda v: v.quantile(low))
    upper = s.groupby(months).transform(lambda v: v.quantile(high))
    return s.clip(lower, upper).to_numpy()


def prepare(panel, rows, scales, window_length=63):
    """Build the tensors for the stock-months in `rows`.

    window_length  63 for the main models, 21 for the short DeepSets model (S21). Everything
                   the short model reads (the window, the statics, out_scale) is computed from
                   the last 21 days only. The only number that uses all 63 days is the loss
                   divisor: it is a weight in the score, never an input, and it is the same for
                   the 63-day and 21-day models so that they are scored in the same way.
    """
    rows = np.asarray(rows)
    meta = panel["meta"].iloc[rows]
    months = meta["month"].to_numpy()

    # --- the window -------------------------------------------------------------------
    stock = np.asarray(panel["X"][rows])[:, -window_length:]            # (n, L)
    market = panel["mkt_win"][months][:, -window_length:]               # (n, L)
    valid = np.isfinite(stock)

    sigma = window_volatility(stock)
    sigma_with_floor = np.maximum(sigma, scales.vol_floor[window_length])

    stock_scaled = np.where(valid, stock / sigma_with_floor[:, None], 0.0)
    # on a missing day the market return is set to 0 too, so the LSTM sees no more than
    # DeepSets (which ignores missing days)
    market_scaled = np.where(valid, market / scales.market_scale, 0.0)
    windows = np.stack([stock_scaled, market_scaled, valid.astype(np.float32)], axis=2)

    # --- the static inputs ------------------------------------------------------------
    size = meta["size_pct"].to_numpy() - 0.5
    log_vol = np.log(sigma_with_floor)
    log_vol = (log_vol - scales.log_vol_mean[window_length]) / scales.log_vol_std[window_length]
    zero_share = zero_return_share(stock)
    zero_share = ((zero_share - scales.zero_share_mean[window_length])
                  / scales.zero_share_std[window_length])
    missing_days = (~valid).sum(axis=1)
    # the 11 quantiles of the window's own (scaled) returns: an order-free summary
    scaled_with_gaps = np.where(valid, stock / sigma_with_floor[:, None], np.nan)
    window_quantiles = np.nanquantile(scaled_with_gaps, QUANTILE_LEVELS, axis=1).T   # (n, 11)
    statics = np.column_stack([size, log_vol, zero_share, missing_days, window_quantiles])

    # --- scales for the forecast and the loss -----------------------------------------
    mean_scale = np.full(len(rows), scales.mean_scale)
    sigma_63 = np.maximum(meta["sigma_win"].to_numpy(), scales.vol_floor[63])

    # --- targets ----------------------------------------------------------------------
    next_days = np.asarray(panel["Y_next"][rows])                       # (n, 23), NaN padded
    next_valid = np.isfinite(next_days)
    next_days = np.where(next_valid, next_days, 0.0)
    relative_return = meta["y_month_xs"].to_numpy()

    def as_tensor(a, dtype=torch.float32):
        return torch.tensor(np.asarray(a), dtype=dtype)   # copies, so the cache is never modified

    return {
        "rows": rows,
        "month": months,
        "windows": as_tensor(windows),
        "statics": as_tensor(statics),
        "out_scale": as_tensor(sigma_with_floor),
        "mean_scale": as_tensor(mean_scale),
        "loss_divisor": as_tensor(sigma_63),
        "next_days": as_tensor(next_days),
        "next_valid": as_tensor(next_valid, dtype=torch.bool),
        "relative_return": as_tensor(relative_return),
    }


def winsorised_target(all_values, all_months, rows):
    """Winsorise using each month's full cross-section, then keep the requested rows.
    (Not used for the main models, whose mean target is the raw relative return; kept for
    the check that compared the two, experiments.run_mean_scaling_check.)"""
    clipped = winsorise_by_month(all_values, all_months)
    return clipped[rows]


def take(data, index):
    """Select some stock-months from a prepared dict (used to make mini-batches)."""
    out = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            out[key] = value[index]
    return out


def unconditional_quantiles(data, max_values=2_000_000, seed=0):
    """The 11 quantiles of next-month daily returns divided by out_scale, pooled over the
    training stock-months. Used to start the quantile head from a sensible distribution."""
    scaled = data["next_days"] / data["out_scale"].unsqueeze(1)
    values = scaled[data["next_valid"]].numpy()
    if len(values) > max_values:
        rng = np.random.default_rng(seed)
        values = rng.choice(values, max_values, replace=False)
    return np.quantile(values, QUANTILE_LEVELS)


def sample_equal_per_month(meta, candidate_rows, total, seed=0):
    """Draw about `total` stock-months with the same number from every month.

    Months are what we evaluate on (every month counts the same), so we also give every month
    the same weight in training. If a month has fewer stock-months than its quota, we take
    them all.
    """
    rng = np.random.default_rng(seed)
    candidate_rows = np.asarray(candidate_rows)
    months = meta["month"].to_numpy()[candidate_rows]
    unique_months = np.unique(months)
    per_month = total // len(unique_months)

    chosen = []
    for m in unique_months:
        rows_of_month = candidate_rows[months == m]
        if len(rows_of_month) <= per_month:
            chosen.append(rows_of_month)
        else:
            chosen.append(rng.choice(rows_of_month, per_month, replace=False))
    return np.sort(np.concatenate(chosen))


def rows_between(meta, first_year, last_year):
    """Rows whose target month falls in [first_year, last_year].

    meta['date'] is the forecast date (a month-end); the target is the following month.
    """
    target_month = pd.to_datetime(meta["date"]) + pd.offsets.MonthBegin(1)
    years = target_month.dt.year.to_numpy()
    return np.flatnonzero((years >= first_year) & (years <= last_year))
