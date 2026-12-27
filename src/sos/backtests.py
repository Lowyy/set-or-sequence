"""Using the forecasts the way a portfolio manager would.

1. Value at risk. Our forecast is one distribution for every day of next month, updated once
   a month. So we check:
     - the hit rate: the share of next month's days whose return falls below the 1%, 2.5% or
       5% quantile (it should be close to 1%, 2.5%, 5%), with an interval from a bootstrap
       over months;
     - the hit rate by group of predicted risk (a good forecast is right for calm and for
       risky stocks, not only on average);
     - the hit rate by day of the month (does the forecast get worse later in the month?);
     - the width of the 5%-95% interval (a forecast can hit the right rate by being very wide).
   We do not use Christoffersen's independence test: hits can cluster within a month even
   when a monthly forecast is right, so the test would ask for more than our forecast claims.

2. Stock selection. Each month, stocks are sorted into ten groups (deciles) on the mean
   forecast. We buy the top decile and sell the bottom one, hold for the month, and measure
   the return, its alpha against the Fama-French five factors plus momentum, the turnover and
   the return after 10 basis points of cost per dollar traded.

Drafted with the help of Claude Code.
"""

import numpy as np
import pandas as pd

from .metrics import block_bootstrap_interval, newey_west_standard_error
from .models import QUANTILE_LEVELS

VAR_LEVELS = [0.01, 0.025, 0.05]
DAY_GROUPS = {"days 1-5": (0, 5), "days 6-10": (5, 10), "days 11-15": (10, 15),
              "days 16-23": (15, 23)}


# ============================================================ value at risk

def hits(quantile_forecasts, next_days, next_valid, level):
    """True on each valid day of next month whose return is below the forecast quantile."""
    k = QUANTILE_LEVELS.index(level)
    threshold = quantile_forecasts[:, k][:, None]          # (n, 1)
    below = (next_days < threshold) & next_valid            # (n, days)
    return below


def hit_rate_table(quantile_forecasts, next_days, next_valid, months):
    """Hit rate at 1%, 2.5% and 5%: each month's hit rate (all valid stock-days of the month),
    averaged over months, with a 95% interval from a 12-month block bootstrap of the same
    monthly rates. Point estimate and interval are about the same number, and every month
    counts the same, as in the loss comparisons."""
    rows = []
    for level in VAR_LEVELS:
        below = hits(quantile_forecasts, next_days, next_valid, level)
        per_month_hits = pd.Series(below.sum(axis=1)).groupby(months).sum()
        per_month_days = pd.Series(next_valid.sum(axis=1)).groupby(months).sum()
        monthly_rate = per_month_hits / per_month_days
        low, high = block_bootstrap_interval(monthly_rate.to_numpy())
        rows.append({"level": level, "hit rate": monthly_rate.mean(),
                     "ci low": low, "ci high": high})
    return pd.DataFrame(rows)


def hit_rate_by_group(quantile_forecasts, next_days, next_valid, group_labels, level=0.05):
    """Hit rate at one level within groups of stock-months (e.g. terciles of predicted risk)."""
    below = hits(quantile_forecasts, next_days, next_valid, level)
    frame = pd.DataFrame({"group": group_labels, "hits": below.sum(axis=1),
                          "days": next_valid.sum(axis=1)})
    totals = frame.groupby("group")[["hits", "days"]].sum()
    return totals["hits"] / totals["days"]


def predicted_risk_terciles(quantile_forecasts, months):
    """Within each month, split stocks into three groups by the width of the 5%-95% interval."""
    width = interval_width(quantile_forecasts)
    frame = pd.DataFrame({"width": width, "month": months})
    ranks = frame.groupby("month")["width"].rank(pct=True)
    return pd.cut(ranks, [0, 1 / 3, 2 / 3, 1], labels=["low risk", "middle", "high risk"])


def hit_rate_by_day_of_month(quantile_forecasts, next_days, next_valid, level=0.05):
    below = hits(quantile_forecasts, next_days, next_valid, level)
    result = {}
    for name, (first, last) in DAY_GROUPS.items():
        days = next_valid[:, first:last].sum()
        result[name] = below[:, first:last].sum() / days if days > 0 else np.nan
    return pd.Series(result)


def interval_width(quantile_forecasts, low=0.05, high=0.95):
    return (quantile_forecasts[:, QUANTILE_LEVELS.index(high)]
            - quantile_forecasts[:, QUANTILE_LEVELS.index(low)])


# ============================================================ decile portfolios

def monthly_factors(ff_daily, target_month_starts):
    """Compound the daily FF factors (and the risk-free rate) over each target month.

    target_month_starts: one Timestamp per month index (the first day of the target month)."""
    ff = ff_daily.copy()
    ff["period"] = pd.to_datetime(ff["date"]).dt.to_period("M")
    columns = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom", "rf"]
    compounded = ff.groupby("period")[columns].apply(lambda g: (1 + g).prod() - 1)
    periods = pd.to_datetime(pd.Series(target_month_starts)).dt.to_period("M")
    return compounded.reindex(periods.to_numpy()).reset_index(drop=True)


def decile_portfolios(forecast, realised_return, months, market_cap, weighting="equal"):
    """Monthly returns of the top-minus-bottom decile portfolio, and the weights held.

    forecast         the mean forecast of each stock-month
    realised_return  next month's actual return (not the relative return)
    market_cap       at the forecast date, for value weighting
    """
    frame = pd.DataFrame({"forecast": forecast, "ret": realised_return,
                          "month": months, "cap": market_cap})
    frame["decile"] = frame.groupby("month")["forecast"].transform(
        lambda f: pd.qcut(f.rank(method="first"), 10, labels=False))

    results = []
    weights = {}
    for month, group in frame.groupby("month"):
        long = group[group["decile"] == 9]
        short = group[group["decile"] == 0]
        if weighting == "value":
            w_long = long["cap"] / long["cap"].sum()
            w_short = short["cap"] / short["cap"].sum()
        else:
            w_long = pd.Series(1 / len(long), index=long.index)
            w_short = pd.Series(1 / len(short), index=short.index)
        long_return = (w_long * long["ret"]).sum()
        short_return = (w_short * short["ret"]).sum()
        results.append({"month": month, "long": long_return, "short": short_return,
                        "long_short": long_return - short_return})
        weights[month] = (w_long, w_short)
    return pd.DataFrame(results).set_index("month"), weights


def turnover(weights, stock_ids):
    """Average monthly turnover of the long-short portfolio, from the weights held.

    For each leg, the one-way turnover is half the sum of the absolute weight changes: the
    share of that leg that is replaced. We add the two legs, so the result goes from 0 to 2
    (1.3 means that about 65% of each leg is replaced every month).

    Simplification: weights at the end of the month are taken as the weights at the start
    (no drift with returns)."""
    months = sorted(weights)
    traded = []
    for previous, current in zip(months[:-1], months[1:]):
        one_month = 0.0
        for side in (0, 1):
            before = pd.Series(weights[previous][side].values,
                               index=stock_ids[weights[previous][side].index])
            after = pd.Series(weights[current][side].values,
                              index=stock_ids[weights[current][side].index])
            change = after.sub(before, fill_value=0.0).abs().sum()
            one_month += change / 2
        traded.append(one_month)
    return float(np.mean(traded))


def factor_alpha(portfolio_returns, factors, lags=6):
    """Monthly alpha of a long-short portfolio against FF5 + momentum, with a Newey-West
    t-statistic. A long-short portfolio is already an excess return, so no risk-free rate."""
    X = factors[["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]].to_numpy()
    y = np.asarray(portfolio_returns)
    design = np.column_stack([np.ones(len(y)), X])
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coefficients
    # standard error of the intercept with Newey-West weights (sandwich formula)
    n, k = design.shape
    bread = np.linalg.inv(design.T @ design)
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    covariance = bread @ meat @ bread
    alpha = coefficients[0]
    t_stat = alpha / np.sqrt(covariance[0, 0])
    return {"alpha_monthly": alpha, "t_stat": t_stat, "months": n}


def summary(long_short, cost_per_dollar=0.001, monthly_turnover=None):
    """Average monthly return, its Newey-West t, the annualised Sharpe ratio, and the
    average return after trading costs if the turnover is given."""
    r = np.asarray(long_short)
    out = {"mean_monthly": r.mean(),
           "t_stat": r.mean() / newey_west_standard_error(r, lags=6),
           "sharpe_annual": r.mean() / r.std() * np.sqrt(12)}
    if monthly_turnover is not None:
        # Replacing a share T of a leg means selling T dollars and buying T dollars, so the
        # dollars traded are 2 x turnover (turnover already adds up the two legs).
        out["mean_monthly_after_costs"] = r.mean() - 2 * monthly_turnover * cost_per_dollar
    return out
