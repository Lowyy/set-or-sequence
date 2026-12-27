"""Benchmarks: simple forecasts the networks must beat.

Distribution benchmarks (11 quantiles of next month's daily returns):
    historical_simulation       the empirical quantiles of the window's own returns.
                                It ignores order completely: the "set" with no learning.
    filtered_historical_sim     the same, but each past return is first divided by the
                                EWMA volatility of that day, and the result is scaled by
                                today's EWMA volatility. EWMA gives recent days more weight,
                                so this is the textbook way to add recency.
    har_quantiles               a HAR regression forecasts next month's volatility from the
                                last day, week, month and quarter; the shape of the
                                distribution comes from the training data.
    linear quantile regression  a linear model on the 63 days, once in chronological order and
                                once sorted from the lowest to the highest return.

Mean benchmarks (next month's relative return):
    reversal   last month's return (stocks that went up tend to come down a bit)
    max        largest daily return of the last month (lottery-like stocks)
    ivol       idiosyncratic volatility of the last month (Fama-French 3-factor residuals)
    cro        chronological return ordering (Mohrschladt, 2021): the correlation between the
               last month's daily returns and the number of days until the month ended
    ridge      ridge regression on the 63 days, chronological or sorted

Drafted with the help of Claude Code.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from .models import QUANTILE_LEVELS, Head, raw_output_to_quantiles

MONTH = 21


# ============================================================ distribution benchmarks

def historical_simulation(stock_windows, last_days=None):
    """Empirical quantiles of each window's returns. stock_windows: (n, L) with NaN missing.

    last_days=21 uses only the most recent 21 days (for the memory check)."""
    if last_days is not None:
        stock_windows = stock_windows[:, -last_days:]
    q = np.nanquantile(stock_windows, QUANTILE_LEVELS, axis=1)    # (11, n)
    return q.T


def ewma_volatility_path(stock_windows, decay=0.94):
    """EWMA variance through the window, day by day.

    variance_today = decay * variance_yesterday + (1 - decay) * return_yesterday^2

    Returns (sigma_before_each_day, sigma_after_last_day):
        sigma_before_each_day  (n, L): the volatility known BEFORE each day's return
        sigma_after_last_day   (n,):   the forecast for the next day, after the window
    The starting variance is the variance of the first 21 days. Missing days do not update.
    """
    n, L = stock_windows.shape
    variance = np.nanvar(stock_windows[:, :MONTH], axis=1)
    variance = np.maximum(variance, 1e-10)
    sigma_before = np.zeros((n, L))
    for day in range(L):
        sigma_before[:, day] = np.sqrt(variance)
        r = stock_windows[:, day]
        has_return = np.isfinite(r)
        updated = decay * variance + (1 - decay) * np.where(has_return, r, 0.0) ** 2
        variance = np.where(has_return, updated, variance)
    return sigma_before, np.sqrt(variance)


def filtered_historical_simulation(stock_windows, decay=0.94):
    """Quantiles of the standardised past returns, scaled by today's EWMA volatility."""
    sigma_before, sigma_now = ewma_volatility_path(stock_windows, decay)
    standardised = stock_windows / sigma_before
    q = np.nanquantile(standardised, QUANTILE_LEVELS, axis=1).T     # (n, 11)
    return q * sigma_now[:, None]


def har_features(stock_windows):
    """Log of the average squared return over the last 1, 5, 21 and 63 days."""
    features = []
    for days in [1, 5, 21, 63]:
        mean_square = np.nanmean(stock_windows[:, -days:] ** 2, axis=1)
        mean_square = np.where(np.isfinite(mean_square), mean_square, np.nan)
        features.append(np.log(np.maximum(mean_square, 1e-8)))
    features = np.stack(features, axis=1)
    # if the very last day is missing, use the 5-day value instead
    features[:, 0] = np.where(np.isfinite(features[:, 0]), features[:, 0], features[:, 1])
    return features


class HAR:
    """log(next month's mean squared daily return) = a + b1*log(1 day) + b5*log(5 days)
    + b21*log(21 days) + b63*log(63 days), fitted by least squares on training data.

    The forecast volatility is exp(prediction / 2). The distribution's shape comes from the
    training data: we standardise next month's daily returns by the forecast volatility and
    take the 11 pooled quantiles."""

    def fit(self, stock_windows, next_days):
        X = har_features(stock_windows)
        target = np.log(np.maximum(np.nanmean(next_days ** 2, axis=1), 1e-8))
        design = np.column_stack([np.ones(len(X)), X])
        self.coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        sigma = self.volatility(stock_windows)
        standardised = next_days / sigma[:, None]
        self.shape = np.nanquantile(standardised, QUANTILE_LEVELS)
        return self

    def volatility(self, stock_windows):
        X = har_features(stock_windows)
        design = np.column_stack([np.ones(len(X)), X])
        return np.exp(design @ self.coefficients / 2)

    def predict(self, stock_windows):
        return self.volatility(stock_windows)[:, None] * self.shape[None, :]


# ============================================================ linear models on the window

def sort_days_by_stock_return(windows):
    """Sort the days of each window from lowest to highest stock return.

    The whole day (stock, market, valid) moves together. Missing days (valid = 0) are put at
    the start so that the valid days always fill the same positions from the end.

    Ties: many days have exactly the same stock return (zero, most often). If tied days kept
    their date order, their market returns would still show which day came first. So tied
    days are sorted by their market return too. Two days that tie on both are identical, so
    the result depends only on the set of days, never on the order they came in."""
    stock = windows[:, :, 0].numpy().copy()
    market = windows[:, :, 1].numpy()
    stock[windows[:, :, 2].numpy() < 0.5] = -1e9      # missing days first
    order = np.lexsort((market, stock), axis=1)        # by stock return, then market return
    order = torch.from_numpy(order).unsqueeze(2).repeat(1, 1, windows.shape[2])
    return torch.gather(windows, 1, order)


class LinearQuantileModel(nn.Module):
    """A linear model from the flattened window (+ statics) to the 11 raw outputs, followed
    by the same non-crossing transformation as the networks. No hidden layer.
    Each day enters with its stock return, market return, valid flag and absolute return."""

    def __init__(self, days, features_per_day, number_of_static_inputs, target="dist"):
        super().__init__()
        self.target = target
        outputs = len(QUANTILE_LEVELS) if target == "dist" else 1
        # +1 feature per day: the absolute stock return (see forward)
        self.linear = nn.Linear(days * (features_per_day + 1) + number_of_static_inputs,
                                outputs)
        with torch.no_grad():
            self.linear.weight.mul_(0.1)

    def start_from_data(self, training_quantiles=None, training_mean=0.0):
        # Same starting point as the networks: we build a throwaway head, let it compute its
        # starting output bias, and copy that bias into the linear model.
        helper = Head(1, self.target)
        helper.start_from_data(training_quantiles, training_mean)
        with torch.no_grad():
            self.linear.bias.copy_(helper.output_layer.bias)

    def forward(self, windows, static_inputs):
        # A linear model cannot make an absolute value or a square by itself, so it could not
        # see volatility from signed returns alone. We give it each day's absolute return too.
        absolute_returns = windows[:, :, 0:1].abs()
        days = torch.cat([windows, absolute_returns], dim=2)
        flat = days.reshape(days.shape[0], -1)
        raw = self.linear(torch.cat([flat, static_inputs], dim=1))
        if self.target == "dist":
            return raw_output_to_quantiles(raw)
        return raw[:, 0]


def with_sorted_windows(data):
    """A copy of a prepared dataset whose windows are sorted (see sort_days_by_stock_return)."""
    out = dict(data)
    out["windows"] = sort_days_by_stock_return(data["windows"])
    return out


# ============================================================ mean benchmarks (signals)

def reversal_signal(stock_windows):
    """Compounded return over the last 21 days."""
    last_month = np.nan_to_num(stock_windows[:, -MONTH:], nan=0.0)
    return np.prod(1 + last_month, axis=1) - 1


def max_signal(stock_windows):
    """Largest daily return over the last 21 days."""
    return np.nanmax(stock_windows[:, -MONTH:], axis=1)


def cro_signal(stock_windows):
    """Correlation between the last 21 daily returns and the number of days until the end of
    the month (20 for the first day, 0 for the last day). Missing days are left out."""
    returns = stock_windows[:, -MONTH:]
    days_until_end = np.arange(MONTH - 1, -1, -1, dtype=float)
    values = np.full(len(returns), np.nan)
    for i in range(len(returns)):
        ok = np.isfinite(returns[i])
        if ok.sum() >= 3 and np.std(returns[i][ok]) > 0:
            values[i] = np.corrcoef(returns[i][ok], days_until_end[ok])[0, 1]
    return values


def ivol_signal(stock_windows, factor_windows):
    """Standard deviation of the residuals of a regression of the last 21 daily returns on the
    three Fama-French factors (market, size, value), stock by stock.

    factor_windows: (n, 21, 3) excess market return, SMB and HML on the same days."""
    values = np.full(len(stock_windows), np.nan)
    returns = stock_windows[:, -MONTH:]
    for i in range(len(returns)):
        ok = np.isfinite(returns[i])
        if ok.sum() < 10:
            continue
        design = np.column_stack([np.ones(ok.sum()), factor_windows[i][ok]])
        coefficients, *_ = np.linalg.lstsq(design, returns[i][ok], rcond=None)
        residuals = returns[i][ok] - design @ coefficients
        values[i] = np.std(residuals, ddof=design.shape[1])
    return values


def calibrate_signal(signal_train, target_train, signal_new):
    """Turn a signal into a return forecast with a pooled linear regression fitted on training
    data, so that it can be scored with the squared error like the other forecasts."""
    ok = np.isfinite(signal_train) & np.isfinite(target_train)
    slope, intercept = np.polyfit(signal_train[ok], target_train[ok], 1)
    forecast = intercept + slope * signal_new
    return np.where(np.isfinite(forecast), forecast, intercept)


def ridge_forecast(train_features, train_target, new_features, alpha):
    """Ridge regression (closed form): coefficients = (X'X + alpha I)^-1 X'y, with an
    unpenalised intercept (we centre X and y first)."""
    x_mean = train_features.mean(axis=0)
    y_mean = train_target.mean()
    X = train_features - x_mean
    y = train_target - y_mean
    k = X.shape[1]
    coefficients = np.linalg.solve(X.T @ X + alpha * len(X) * np.eye(k), X.T @ y)
    return y_mean + (new_features - x_mean) @ coefficients


def flat_features(data, sorted_days=False):
    """Flatten a prepared dataset's windows and statics into one row per stock-month."""
    windows = data["windows"]
    if sorted_days:
        windows = sort_days_by_stock_return(windows)
    absolute_returns = windows[:, :, 0:1].abs()      # as in LinearQuantileModel
    days = torch.cat([windows, absolute_returns], dim=2)
    flat = days.reshape(days.shape[0], -1).numpy()
    return np.column_stack([flat, data["statics"].numpy()])


def factor_windows_for(panel_meta_months, month_end_days, daily_days, ff, days=MONTH):
    """For each stock-month, the three FF factors on the last `days` days of its window.

    month_end_days[m] is the trading-day index of month-end m; daily_days the calendar."""
    ff = ff.set_index("date")[["mkt_rf", "smb", "hml"]]
    by_month = {}
    for m in np.unique(panel_meta_months):
        t = month_end_days[m]
        dates = pd.to_datetime(daily_days[t - days + 1:t + 1])
        by_month[m] = ff.reindex(dates).to_numpy()
    return np.stack([by_month[m] for m in panel_meta_months])
