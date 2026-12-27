"""Diagnostics on the saved test forecasts (descriptive, outside the six primary tests).

Run after `python -m sos.walkforward score <run>`. Nothing is trained or refitted here. We
only read the forecasts that the walk-forward saved in <cache>/walkforward/<run>/results/
and look at them from the other angles listed in the method (section 3.7):

Distribution target
  - the loss by group of quantile levels: lower tail (1-5%), centre (10-90%) and upper tail
    (95-99%). Where does one model do better than another?
  - value at risk at 1%, 2.5% and 5%: the hit rates, the hit rate by tercile of predicted risk
    and by day of the month, and the width of the 5%-95% interval.
Mean target
  - the rank IC of every model, and the paired monthly IC differences for five pairs;
  - top-minus-bottom decile portfolios, equal- and value-weighted, with the alpha against
    FF5 + momentum, the turnover and the return after costs;
  - the same portfolios bought one day later (skip a day), against the bid-ask bounce.
Over time
  - the gains of every primary and secondary pair by five-year block, with the share of months
    won, the monthly loss differences, and the months that make up most of each gain.

None of these numbers is used to choose anything, and none of them is in the Holm family.
The tables go to <cache>/walkforward/<run>/results/diagnostics/.

    python -m sos.diagnostics test --config cache/full/config.toml

Drafted with the help of Claude Code.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import backtests, metrics
from .config import load_config
from .features import rows_between
from .losses import pinball_loss_per_level
from .models import QUANTILE_LEVELS
from .walkforward import data_fingerprint
from .windows import load_panel

# The quantile levels in each group (the method, section 3.5).
LEVEL_GROUPS = {
    "lower tail 1-5%": [0.01, 0.025, 0.05],
    "centre 10-90%": [0.10, 0.25, 0.50, 0.75, 0.90],
    "upper tail 95-99%": [0.95, 0.975, 0.99],
}

# Pairs (richer, restricted) whose loss we split by group of levels: the three primary
# distribution tests and B against D.
DIST_PAIRS = [("A", "D"), ("A", "B"), ("A", "M"), ("B", "D")]

# Pairs (richer, restricted, what the difference measures) for the rank IC, as in the method.
RANK_IC_PAIRS = [
    ("A", "D", "order of any kind"),
    ("A", "B", "order within the 21-day blocks"),
    ("B", "D", "which 21-day block each day is in"),
    ("A", "Ridge_chronological", "non-linear sequence model over a linear one"),
    ("S", "M", "the set of days over the static summaries"),
]

CHUNK = 50_000      # stock-months per piece when computing the pinball loss (saves memory)


def load_test_data(cfg, folder, panel, settings, forecasts):
    """Everything about the test stock-months that the diagnostics need, in the same order
    as the saved forecasts: next month's daily returns, the loss divisor, the realised
    monthly returns, the market value at the forecast date."""
    meta = panel["meta"]
    rows, divisor = [], []
    for first, last in settings["test_blocks"]:
        block_rows = rows_between(meta, first, last)
        scales = json.loads((folder / f"block_{first}_{last}" / "scales.json").read_text())
        # the same divisor as in the main score: the 63-day volatility with the floor of
        # this block's training sample (json stores the key 63 as the string "63")
        floor = scales["vol_floor"]["63"]
        divisor.append(np.maximum(meta["sigma_win"].to_numpy()[block_rows], floor))
        rows.append(block_rows)
    rows = np.concatenate(rows)
    divisor = np.concatenate(divisor)

    test_meta = meta.iloc[rows]
    for target in ["dist", "mean"]:
        check_alignment(forecasts[target], rows, test_meta, target)

    next_days = np.asarray(panel["Y_next"][rows], dtype=np.float32)      # NaN-padded days
    next_valid = np.isfinite(next_days)
    data = {
        "rows": rows,
        "month": test_meta["month"].to_numpy(),
        "date": test_meta["date"].to_numpy(),
        "permno": test_meta["permno"].to_numpy(),
        "next_days": np.where(next_valid, next_days, 0.0).astype(np.float32),
        "next_valid": next_valid,
        "loss_divisor": divisor.astype(np.float32),
        "relative_return": test_meta["y_month_xs"].to_numpy(),
        "return": test_meta["y_month"].to_numpy(),
        "cap": test_meta["cap"].to_numpy(),
    }
    for name in ["relative_return", "return", "cap"]:
        if not np.all(np.isfinite(data[name])):
            raise SystemExit(f"some test stock-months have no {name}")
    return data


def check_alignment(saved, rows, test_meta, target):
    """Stop if the saved forecasts are not about exactly these stock-months, in this order.
    A forecast compared with another stock's return would give wrong results without any error."""
    if not (np.array_equal(saved["rows"], rows)
            and np.array_equal(saved["permno"], test_meta["permno"].to_numpy())
            and np.array_equal(saved["month"], test_meta["month"].to_numpy())):
        raise SystemExit(f"the saved {target} forecasts are not aligned with the test rows")


# ============================================================ distribution target

def loss_per_level(quantile_forecasts, data):
    """Pinball loss of every stock-month at each of the 11 levels (n, 11), computed in pieces."""
    pieces = []
    for start in range(0, len(quantile_forecasts), CHUNK):
        part = slice(start, start + CHUNK)
        pieces.append(pinball_loss_per_level(
            torch.as_tensor(quantile_forecasts[part], dtype=torch.float32),
            torch.as_tensor(data["next_days"][part]),
            torch.as_tensor(data["next_valid"][part]),
            torch.as_tensor(data["loss_divisor"][part])).numpy())
    return np.concatenate(pieces)


def losses_by_group(per_level):
    """Average the per-level losses (n, 11) within each group of levels, equal weights."""
    out = {}
    for group, levels in LEVEL_GROUPS.items():
        columns = [QUANTILE_LEVELS.index(level) for level in levels]
        out[group] = per_level[:, columns].mean(axis=1)
    return out


def level_group_losses(dist, data, main_losses, log=print):
    """The loss of every distribution model by group of levels, and the gains of the pairs in
    DIST_PAIRS within each group.

    Within a group the levels get equal weights. With all 11 levels this is exactly the main
    loss, which we check against the scored table as a safeguard."""
    months = data["month"]
    group_loss = {}            # model -> {group: loss of each stock-month}
    table = []
    for name in dist.files:
        if name in ("rows", "month", "permno", "date"):
            continue
        per_level = loss_per_level(dist[name], data)
        all_levels = per_level.mean(axis=1)
        check = metrics.monthly_average(all_levels, months).mean()
        if abs(check - main_losses[name]) > 1e-5 * main_losses[name]:
            raise SystemExit(f"{name}: loss {check} differs from the scored loss "
                             f"{main_losses[name]}")
        group_loss[name] = losses_by_group(per_level)
        row = {"model": name, "all levels": check}
        for group in LEVEL_GROUPS:
            row[group] = metrics.monthly_average(group_loss[name][group], months).mean()
        table.append(row)
        log(f"    level groups: {name}")
    table = pd.DataFrame(table)

    pairs = []
    for richer, restricted in DIST_PAIRS:
        for group in LEVEL_GROUPS:
            result = metrics.compare(group_loss[restricted][group], group_loss[richer][group],
                                     months)
            pairs.append({"richer": richer, "restricted": restricted, "levels": group,
                          **result})
    return table, pd.DataFrame(pairs)


def value_at_risk_checks(dist, data, log=print):
    """Hit rates at 1%, 2.5% and 5%, hit rate (5%) by tercile of predicted risk and by day of
    the month, and the average width of the 5%-95% interval, for every distribution model."""
    months = data["month"]
    hit_rates, by_risk, by_day = [], [], []
    for name in dist.files:
        if name in ("rows", "month", "permno", "date"):
            continue
        q = dist[name]
        table = backtests.hit_rate_table(q, data["next_days"], data["next_valid"], months)
        table.insert(0, "model", name)
        hit_rates.append(table)

        terciles = backtests.predicted_risk_terciles(q, months)
        risk = backtests.hit_rate_by_group(q, data["next_days"], data["next_valid"],
                                           terciles.to_numpy())
        width = backtests.interval_width(q)
        by_risk.append({"model": name, **risk.to_dict(),
                        "interval width 5-95%": metrics.monthly_average(width, months).mean()})

        day = backtests.hit_rate_by_day_of_month(q, data["next_days"], data["next_valid"])
        by_day.append({"model": name, **day.to_dict()})
        log(f"    value at risk: {name}")
    return pd.concat(hit_rates, ignore_index=True), pd.DataFrame(by_risk), pd.DataFrame(by_day)


# ============================================================ mean target

def rank_ic_tables(mean, data, log=print):
    """Rank IC of every mean model (not the zero forecast, which ranks nothing), and the paired
    monthly IC differences of RANK_IC_PAIRS."""
    monthly_ic, summary = {}, []
    for name in mean.files:
        if name in ("rows", "month", "permno", "date", "zero"):
            continue
        monthly_ic[name] = metrics.rank_ic_by_month(mean[name], data["relative_return"],
                                                    data["month"])
        summary.append({"model": name, **metrics.summarise_rank_ic(monthly_ic[name])})
        log(f"    rank IC: {name}")
    pairs = []
    for richer, restricted, meaning in RANK_IC_PAIRS:
        pairs.append({"richer": richer, "restricted": restricted, "measures": meaning,
                      **metrics.compare_rank_ic(monthly_ic[restricted], monthly_ic[richer])})
    return pd.DataFrame(summary), pd.DataFrame(pairs), pd.DataFrame(monthly_ic)


def target_month_factors(cfg, data, skip_first_day=False):
    """FF5 + momentum compounded over each target month (indexed by month number).

    With skip_first_day, the first trading day of each month is left out, so that the factors
    cover the same days as the skip-a-day portfolios."""
    ff = pd.read_parquet(cfg.ff_daily)
    if skip_first_day:
        period = pd.to_datetime(ff["date"]).dt.to_period("M")
        ff = ff[ff.groupby(period).cumcount() > 0]
    forecast_dates = pd.Series(data["date"]).groupby(data["month"]).first()
    factors = backtests.monthly_factors(ff, pd.to_datetime(forecast_dates)
                                        + pd.offsets.MonthBegin(1))
    factors.index = forecast_dates.index
    if factors.isna().any().any():
        raise SystemExit("the factor file does not cover every target month")
    return factors


def decile_tables(forecasts, realised, months, cap, permno, factors, log=print):
    """Top-minus-bottom decile portfolios of every mean model, equal- and value-weighted.

    forecasts  dict model -> mean forecast of each stock-month
    realised   the return earned by holding the stock (delisting returns included)
    cap        market value at the forecast date, for the value weights
    factors    FF5 + momentum over the same holding period, for the alpha

    We buy the decile with the highest forecast and sell the one with the lowest."""
    rows, monthly = [], {}
    for name, forecast in forecasts.items():
        for weighting in ["equal", "value"]:
            returns, weights = backtests.decile_portfolios(forecast, realised, months, cap,
                                                           weighting)
            monthly_turnover = backtests.turnover(weights, permno)
            alpha = backtests.factor_alpha(returns["long_short"].to_numpy(),
                                           factors.loc[returns.index])
            rows.append({"model": name, "weighting": weighting,
                         "long": returns["long"].mean(), "short": returns["short"].mean(),
                         **backtests.summary(returns["long_short"],
                                             monthly_turnover=monthly_turnover),
                         "turnover": monthly_turnover,
                         "alpha_monthly": alpha["alpha_monthly"], "alpha_t": alpha["t_stat"]})
            monthly[f"{name} {weighting}"] = returns["long_short"]
        log(f"    deciles: {name}")
    return pd.DataFrame(rows), pd.DataFrame(monthly)


def skip_first_day(next_days, next_valid):
    """Next month's return of a position bought at the close of the first trading day,
    instead of at the close of the forecast date (the last day of the month).

    Why: the first return after the forecast date carries the bid-ask bounce. A stock whose
    last trade of the month was at the bid looks like it fell, and its next trade at the ask
    looks like a rebound that no investor could earn. Short-term reversal signals pick this up,
    so we check whether the decile spreads survive without that day.

    - Each stock's first valid return of the month is dropped. If the stock did not trade on
      the first day, its first return covers that day too, so it is the one we drop.
    - Delisting returns are part of the daily returns (on the delisting day), so they stay.
    - A stock with nothing left after its first return (it delisted on the first day, for
      example) cannot be bought at that close: NaN, and it is left out that month.
    """
    first = np.argmax(next_valid, axis=1)          # position of the first valid return
    held = next_valid.copy()
    held[np.arange(len(first)), first] = False
    growth = np.where(held, 1 + next_days, 1.0).prod(axis=1)
    return np.where(held.any(axis=1), growth - 1, np.nan)


# ============================================================ gains over time

def month_table(data, settings):
    """One row per month (indexed by month number): the target month and its test block."""
    dates = pd.to_datetime(pd.Series(data["date"]).groupby(data["month"]).first())
    target = (dates + pd.offsets.MonthBegin(1)).dt.to_period("M")
    block = pd.Series("", index=dates.index)
    for first, last in settings["test_blocks"]:
        block[(target.dt.year >= first) & (target.dt.year <= last)] = f"{first}-{last}"
    return pd.DataFrame({"target_month": target.astype(str), "block": block})


def all_pairs(settings):
    """The primary tests and the secondary comparisons, as (target, richer, restricted)."""
    return [(target, richer, restricted) for target, restricted, richer
            in settings["primary_tests"] + settings["secondary_comparisons"]]


def loss_differences(monthly_losses, months, pairs):
    """Each month: the restricted model's loss minus the richer model's (positive when the
    richer model did better). Added up over time, it shows when the gains came."""
    table = months.copy()
    for target, richer, restricted in pairs:
        table[f"{target} {richer} vs {restricted}"] = (monthly_losses[f"{target} {restricted}"]
                                                       - monthly_losses[f"{target} {richer}"])
    return table


def gains_by_block(monthly_losses, months, pairs):
    """For each pair, in each five-year block and over the whole test: the gain of the richer
    model in % of the restricted model's loss, its Newey-West t-statistic, and the share of
    months in which the richer model had the lower loss."""
    periods = {block: months["block"] == block for block in months["block"].unique()}
    periods["all"] = months["block"] != ""
    rows = []
    for target, richer, restricted in pairs:
        restricted_loss = monthly_losses[f"{target} {restricted}"]
        gain = restricted_loss - monthly_losses[f"{target} {richer}"]
        for block, inside in periods.items():
            g = gain[inside].to_numpy()
            rows.append({"target": target, "richer": richer, "restricted": restricted,
                         "block": block, "months": len(g),
                         "gain_pct": 100 * g.mean() / restricted_loss[inside].mean(),
                         "t_stat": g.mean() / metrics.newey_west_standard_error(g, lags=6),
                         "richer_wins": (g > 0).mean()})
    return pd.DataFrame(rows)


def influential_months(monthly_losses, months, pairs, top=5):
    """How much of each distribution gain comes from a few months. For each pair: the gain over
    all months, without March 2020 (the COVID crash), and without the `top` months with the
    largest gains, and the share of the total gain that those months make up. Descriptive:
    the main results keep every month."""
    rows = []
    for target, richer, restricted in pairs:
        if target != "dist":
            continue                     # the mean target has no gain to explain
        restricted_loss = monthly_losses[f"{target} {restricted}"]
        gain = restricted_loss - monthly_losses[f"{target} {richer}"]
        biggest = gain.nlargest(top).index

        def gain_pct(keep):
            return 100 * gain[keep].mean() / restricted_loss[keep].mean()

        rows.append({"richer": richer, "restricted": restricted,
                     "gain_pct": gain_pct(gain.index),
                     "without_2020_03": gain_pct(months.index[months["target_month"] != "2020-03"]),
                     f"without_top_{top}": gain_pct(gain.index.difference(biggest)),
                     f"share_of_gain_from_top_{top}": gain[biggest].sum() / gain.sum(),
                     "top_months": ", ".join(months.loc[biggest, "target_month"])})
    return pd.DataFrame(rows)


# ============================================================ everything

def run(cfg, run_name, log=print):
    folder = cfg.cache / "walkforward" / run_name
    results = folder / "results"
    if not (results / "losses.csv").exists():
        raise SystemExit(f"score the run first: python -m sos.walkforward score {run_name}")
    info = json.loads((folder / "run_info.json").read_text())
    panel = load_panel(cfg)
    if info["data_fingerprint"] != data_fingerprint(cfg, panel):
        raise SystemExit("the data changed since this run was made")
    out = results / "diagnostics"
    out.mkdir(exist_ok=True)

    forecasts = {target: np.load(results / f"forecasts_{target}.npz")
                 for target in ["dist", "mean"]}
    data = load_test_data(cfg, folder, panel, info["settings"], forecasts)
    scored = pd.read_csv(results / "losses.csv")
    main_losses = scored[scored["target"] == "dist"].set_index("model")["loss"].to_dict()
    log(f"{len(data['rows']):,} test stock-months, {len(np.unique(data['month']))} months")

    groups, group_pairs = level_group_losses(forecasts["dist"], data, main_losses, log=log)
    hit_rates, by_risk, by_day = value_at_risk_checks(forecasts["dist"], data, log=log)
    ic, ic_pairs, ic_monthly = rank_ic_tables(forecasts["mean"], data, log=log)

    # deciles: every mean model except the zero forecast, which ranks nothing
    mean_models = {name: forecasts["mean"][name] for name in forecasts["mean"].files
                   if name not in ("rows", "month", "permno", "date", "zero")}
    deciles, deciles_monthly = decile_tables(
        mean_models, data["return"], data["month"], data["cap"], data["permno"],
        target_month_factors(cfg, data), log=log)

    # the same portfolios, bought at the close of the first trading day of the month. First
    # check that compounding next month's daily returns gives the monthly return we used above.
    full_month = np.where(data["next_valid"], 1 + data["next_days"], 1.0).prod(axis=1) - 1
    if not np.allclose(full_month, data["return"], atol=1e-5):
        raise SystemExit("compounding next month's daily returns does not give y_month")
    skip_return = skip_first_day(data["next_days"], data["next_valid"])
    ok = np.isfinite(skip_return)
    log(f"skip a day: {(~data['next_valid'][:, 0]).sum():,} stock-months without a return on "
        f"the first day, {(~ok).sum():,} with no return left (left out)")
    skip, skip_monthly = decile_tables(
        {name: forecast[ok] for name, forecast in mean_models.items()}, skip_return[ok],
        data["month"][ok], data["cap"][ok], data["permno"][ok],
        target_month_factors(cfg, data, skip_first_day=True), log=log)

    # gains over time, from the monthly losses of the score
    monthly_losses = pd.read_csv(results / "monthly_losses.csv", index_col=0)
    months = month_table(data, info["settings"])
    pairs = all_pairs(info["settings"])
    by_block = gains_by_block(monthly_losses, months, pairs)
    differences = loss_differences(monthly_losses, months, pairs)
    influential = influential_months(monthly_losses, months, pairs)
    # safeguard: over all months, the t-statistics must be those of the primary tests
    primary = pd.read_csv(results / "primary_tests.csv")
    for _, test in primary.iterrows():
        row = by_block[(by_block["target"] == test["target"]) & (by_block["block"] == "all")
                       & (by_block["richer"] == test["richer"])
                       & (by_block["restricted"] == test["restricted"])]
        if not np.isclose(row["t_stat"].item(), test["t_stat"]):
            raise SystemExit(f"block table does not reproduce the primary test {test.to_dict()}")

    groups.to_csv(out / "loss_by_level_group.csv", index=False)
    group_pairs.to_csv(out / "loss_by_level_group_pairs.csv", index=False)
    hit_rates.to_csv(out / "var_hit_rates.csv", index=False)
    by_risk.to_csv(out / "var_by_risk_tercile.csv", index=False)
    by_day.to_csv(out / "var_by_day_of_month.csv", index=False)
    ic.to_csv(out / "rank_ic.csv", index=False)
    ic_pairs.to_csv(out / "rank_ic_pairs.csv", index=False)
    ic_monthly.to_csv(out / "rank_ic_monthly.csv")
    deciles.to_csv(out / "deciles.csv", index=False)
    deciles_monthly.to_csv(out / "deciles_monthly_long_short.csv")
    skip.to_csv(out / "deciles_skip_a_day.csv", index=False)
    skip_monthly.to_csv(out / "deciles_skip_a_day_monthly_long_short.csv")
    by_block.to_csv(out / "gains_by_block.csv", index=False)
    differences.to_csv(out / "monthly_loss_differences.csv")
    influential.to_csv(out / "influential_months.csv", index=False)

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        log("--- distribution loss by group of levels")
        log(groups.round(6).to_string(index=False))
        log("--- gains by group of levels (richer minus restricted; descriptive)")
        log(group_pairs.drop(columns=["months"]).round(4).to_string(index=False))
        log("--- value at risk: hit rates (average of the monthly rates, 12-month block bootstrap)")
        log(hit_rates.round(4).to_string(index=False))
        log("--- 5% hit rate by tercile of predicted risk, and the 5%-95% interval width")
        log(by_risk.round(4).to_string(index=False))
        log("--- 5% hit rate by day of the target month")
        log(by_day.round(4).to_string(index=False))
        log("--- rank IC of the mean models")
        log(ic.round(4).to_string(index=False))
        log("--- paired monthly IC differences (richer minus restricted)")
        log(ic_pairs.round(4).to_string(index=False))
        log("--- top-minus-bottom decile portfolios (monthly, decimals)")
        log(deciles.round(4).to_string(index=False))
        log("--- the same, bought at the close of the first trading day")
        log(skip.round(4).to_string(index=False))
        log("--- gains by five-year block (richer minus restricted, % of the restricted loss)")
        log(by_block.round(4).to_string(index=False))
        log("--- how much of the distribution gains comes from a few months")
        log(influential.round(4).to_string(index=False))


if __name__ == "__main__":
    args = sys.argv[1:]
    config_path = None
    if "--config" in args:
        i = args.index("--config")
        config_path = Path(args[i + 1])
        del args[i:i + 2]
    if len(args) != 1:
        raise SystemExit("usage: python -m sos.diagnostics <run name> [--config <file>]")
    cfg = load_config(config_path)
    log_file = open(cfg.cache / "walkforward" / args[0] / "results" / "diagnostics_log.txt",
                    "a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(str(message) + "\n")
        log_file.flush()

    run(cfg, args[0], log=log)
