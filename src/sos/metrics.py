"""Comparing two forecasts: monthly loss differences, Newey-West t-statistics, a block
bootstrap and the Holm correction. Also the rank IC of the mean forecasts (a secondary
metric, see the section at the end).

Why monthly: all stocks in a month are hit by the same market news, so their forecast errors
are not independent. Treating 2,000 stocks as 2,000 independent observations would make every
difference look significant. Instead, each month we average the loss difference over the
stocks, and we treat the months as the observations.

Why Newey-West: months can still be correlated with the next months (calm and stressed
periods last), so the standard error allows for correlation up to `lags` months.

Drafted with the help of Claude Code.
"""

import numpy as np
import pandas as pd
from scipy import stats


def monthly_average(values, months):
    """Average of `values` within each month (a pandas Series indexed by month)."""
    return pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(months)).mean()


def newey_west_standard_error(series, lags=6):
    """Standard error of the mean of a time series, allowing for autocorrelation.

    Long-run variance = variance + 2 * sum over lags of (weight * autocovariance),
    with Bartlett weights 1 - lag / (lags + 1), which shrink for distant lags.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    deviations = x - x.mean()
    long_run_variance = np.sum(deviations ** 2) / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        autocovariance = np.sum(deviations[lag:] * deviations[:-lag]) / n
        long_run_variance += 2 * weight * autocovariance
    return np.sqrt(long_run_variance / n)


def block_bootstrap_interval(series, block_length=12, draws=2000, seed=0, level=0.95):
    """Confidence interval for the mean, resampling blocks of consecutive months.

    Blocks keep the correlation between neighbouring months inside each resample.
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    number_of_blocks = int(np.ceil(n / block_length))
    means = []
    for _ in range(draws):
        starts = rng.integers(0, n - block_length + 1, size=number_of_blocks)
        sample = np.concatenate([x[s:s + block_length] for s in starts])[:n]
        means.append(sample.mean())
    alpha = (1 - level) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def compare(loss_restricted, loss_richer, months, lags=6, bootstrap=True):
    """Is the richer forecast better than the restricted one?

    The gain is restricted loss minus richer loss, so a positive gain means the richer
    forecast (for example A, which sees the order) is better.

    Returns a dict with the average monthly gain, the gain in % of the restricted loss,
    the Newey-West t-statistic, the two-sided p-value and the number of months.
    """
    restricted = monthly_average(loss_restricted, months)
    richer = monthly_average(loss_richer, months)
    gain = restricted - richer

    standard_error = newey_west_standard_error(gain.to_numpy(), lags)
    t_stat = gain.mean() / standard_error
    p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))

    result = {
        "gain": gain.mean(),
        "gain_pct": 100 * gain.mean() / restricted.mean(),
        "t_stat": t_stat,
        "p_value": p_value,
        "months": len(gain),
    }
    if bootstrap:
        low, high = block_bootstrap_interval(gain.to_numpy())
        result["ci_low"], result["ci_high"] = low, high
    return result


def holm(p_values):
    """Holm correction for several tests at once. Returns adjusted p-values, same order.

    Sort the p-values from smallest to largest. Multiply the smallest by the number of tests,
    the next by (number - 1), and so on, and never let an adjusted p-value go down.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted


# ============================================================ rank IC (mean target)
#
# The squared error asks "how close is the forecast to the realised return?". The rank IC
# asks a different question: "does the forecast put the stocks in the right order?".
# A model can rank stocks well and still have a poor squared error, for example if its
# forecasts are all much too small. The rank IC is a secondary metric: models are trained,
# tuned and tested (primary tests) on the squared error only.


def rank_ic_by_month(forecast, realised, months):
    """Spearman rank correlation between forecast and realised return, month by month.

    Each month we rank the stocks by their forecast and by their realised return, and take
    the (Pearson) correlation of the two rankings. Tied values get the average of their
    ranks. A month where every stock has the same forecast (for example the zero forecast)
    has no ranking at all, so its IC is undefined (NaN), not zero.

    All models must be scored on the same stock-months, so missing values are an error here
    rather than something we silently drop.

    Returns a pandas Series: one IC per month, indexed by month.
    """
    forecast = np.asarray(forecast, dtype=float)
    realised = np.asarray(realised, dtype=float)
    months = np.asarray(months)
    if not (np.all(np.isfinite(forecast)) and np.all(np.isfinite(realised))):
        raise ValueError("forecasts and realised returns must all be finite")

    ic = {}
    for month in np.unique(months):
        in_month = months == month
        f = forecast[in_month]
        y = realised[in_month]
        if len(f) < 3 or np.all(f == f[0]) or np.all(y == y[0]):
            ic[month] = np.nan            # no ranking to compare
            continue
        ic[month] = np.corrcoef(stats.rankdata(f), stats.rankdata(y))[0, 1]
    return pd.Series(ic)


def summarise_rank_ic(monthly_ic, lags=6, bootstrap=True):
    """Summary of one model's monthly ICs.

    mean_ic         equal-weighted average over months
    sd_ic           standard deviation over months
    icir            mean_ic / sd_ic (a monthly ratio, not annualised): how large the IC is
                    compared with how much it moves from month to month
    share_positive  share of months with a positive IC
    t_stat, p_value Newey-West test that the average IC is zero
    ci_low, ci_high 95% block-bootstrap interval of the average IC
    Months with an undefined IC are left out and counted in months_undefined.
    """
    ic = monthly_ic.dropna()
    result = {"months": len(ic), "months_undefined": int(monthly_ic.isna().sum())}
    if len(ic) < 2:
        # nothing to summarise (e.g. the zero forecast): report it as undefined
        for key in ["mean_ic", "sd_ic", "icir", "share_positive", "t_stat", "p_value"]:
            result[key] = np.nan
        return result

    t_stat = ic.mean() / newey_west_standard_error(ic.to_numpy(), lags)
    result.update({
        "mean_ic": ic.mean(),
        "sd_ic": ic.std(ddof=1),
        "icir": ic.mean() / ic.std(ddof=1),
        "share_positive": (ic > 0).mean(),
        "t_stat": t_stat,
        "p_value": 2 * (1 - stats.norm.cdf(abs(t_stat))),
    })
    if bootstrap:
        result["ci_low"], result["ci_high"] = block_bootstrap_interval(ic.to_numpy())
    return result


def compare_rank_ic(ic_restricted, ic_richer, lags=6, bootstrap=True):
    """Does the richer model rank stocks better than the restricted one?

    Same order of arguments as `compare`. For every month we take the difference
        IC of the richer model - IC of the restricted model
    and test whether its average is zero (Newey-West t, block-bootstrap interval). Testing
    each model's IC against zero separately would not tell us that one is better than the
    other; the paired monthly difference does. Only months where both ICs are defined are
    used.
    """
    both = pd.concat({"restricted": ic_restricted, "richer": ic_richer}, axis=1).dropna()
    difference = both["richer"] - both["restricted"]
    t_stat = difference.mean() / newey_west_standard_error(difference.to_numpy(), lags)
    result = {
        "mean_difference": difference.mean(),
        "share_positive": (difference > 0).mean(),
        "t_stat": t_stat,
        "p_value": 2 * (1 - stats.norm.cdf(abs(t_stat))),
        "months": len(difference),
    }
    if bootstrap:
        result["ci_low"], result["ci_high"] = block_bootstrap_interval(difference.to_numpy())
    return result
