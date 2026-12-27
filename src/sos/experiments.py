"""Running the experiments on the development years: benchmarks, tuning, diagnostics and
the secondary measures (rank IC, decile portfolios).

Development uses only data whose target month is in 1973-1995:
    training    target months 1973-1990 (a sample of 150,000 stock-months, the same number
                from every month)
    validation  target months 1991-1995 (all stock-months)

Every finished fit is written to a ledger (a CSV file) and its weights to a checkpoint.
If the program stops, running it again skips the fits that are already in the ledger.

    python -m sos.experiments benchmarks     # benchmark scores on 1991-1995
    python -m sos.experiments tune           # the 32 tuning fits
    python -m sos.experiments static         # the static MLP (a diagnostic, 4 small fits)
    python -m sos.experiments s21            # the number of epochs of S21 (one fit)
    python -m sos.experiments meancheck      # raw vs winsorised mean target (done before tuning)
    python -m sos.experiments rankic         # rank IC of the mean models (secondary metric)
    python -m sos.experiments deciles        # top-minus-bottom decile portfolios (secondary)

Drafted with the help of Claude Code.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import backtests, benchmarks, features, metrics, train
from .config import load_config
from .data import load_daily
from .losses import pinball_loss, trapezoid_level_weights
from .models import count_parameters, make_model
from .windows import load_panel

TRAIN_YEARS = (1973, 1990)
VALIDATION_YEARS = (1991, 1995)
TRAINING_SAMPLE_SIZE = 150_000

# The tuning grid: 4 versions x 2 targets x 2 sizes x 2 learning rates = 32 fits, one seed.
VERSIONS = ["A", "B", "D", "S"]          # S = DeepSets
TARGETS = ["dist", "mean"]
SIZES = [32, 64]
# 3e-3 made the chronological LSTM unstable in the simulation check (it got worse after one
# epoch), which would bias the comparison against A. So the grid is 3e-4 and 1e-3.
LEARNING_RATES = [3e-4, 1e-3]
SEED = 1729

# Penalty grids of the linear benchmarks, searched on the validation years.
LINEAR_QR_WEIGHT_DECAYS = [1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0, 100.0]
LINEAR_QR_LEARNING_RATE = 3e-3
RIDGE_ALPHAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


def development_data(cfg, window_length=63):
    """Load the panel and build the training sample and the validation set."""
    panel = load_panel(cfg)
    meta = panel["meta"]
    train_candidates = features.rows_between(meta, *TRAIN_YEARS)
    validation_rows = features.rows_between(meta, *VALIDATION_YEARS)
    train_rows = features.sample_equal_per_month(meta, train_candidates,
                                                 TRAINING_SAMPLE_SIZE, seed=SEED)
    scales = features.fit_scales(panel, train_rows)
    tr = features.prepare(panel, train_rows, scales, window_length)
    va = features.prepare(panel, validation_rows, scales, window_length)
    return panel, scales, tr, va, train_candidates


# ============================================================ benchmarks

def monthly_mean(values, months):
    return pd.Series(values).groupby(months).mean().mean()


def run_benchmarks(cfg, log=print):
    """Score every benchmark on the validation months; returns a summary table and saves the
    per-stock-month losses (needed later for paired comparisons)."""
    panel, scales, tr, va, train_candidates = development_data(cfg)
    out_dir = cfg.cache / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = panel["X"]
    train_windows_all = np.asarray(X[train_candidates])
    val_windows = np.asarray(X[va["rows"]])
    val_next = np.asarray(panel["Y_next"][va["rows"]])
    train_next_all = np.asarray(panel["Y_next"][train_candidates])
    losses = {}

    def add_distribution(name, forecasts):
        loss = train.score(forecasts, va, "dist")
        losses[name] = loss
        trapezoid = pinball_loss(torch.as_tensor(forecasts, dtype=torch.float32),
                                 va["next_days"], va["next_valid"], va["loss_divisor"],
                                 trapezoid_level_weights()).numpy()
        raw = train.score(forecasts, va, "dist", divide_by_volatility=False)
        log(f"{name:28s} pinball {monthly_mean(loss, va['month']):.5f}"
            f"   trapezoid {monthly_mean(trapezoid, va['month']):.5f}"
            f"   raw pinball (x1000) {1000 * monthly_mean(raw, va['month']):.5f}")

    log("--- distribution, validation 1991-1995 (pinball divided by volatility, equal weights)")
    add_distribution("HS 63 days", benchmarks.historical_simulation(val_windows))
    add_distribution("HS 21 days", benchmarks.historical_simulation(val_windows, last_days=21))
    add_distribution("Filtered HS (EWMA 0.94)",
                     benchmarks.filtered_historical_simulation(val_windows))
    har = benchmarks.HAR().fit(train_windows_all, train_next_all)
    log(f"HAR coefficients (const, 1d, 5d, 21d, 63d): {np.round(har.coefficients, 3)}")
    add_distribution("HAR", har.predict(val_windows))

    # The penalties (and the linear model's number of epochs) chosen here are frozen for the
    # walk-forward refits, so we write them down.
    chosen = {"linear_qr": {}, "ridge_alpha": {}}
    start_quantiles = features.unconditional_quantiles(tr)
    for sorted_days in [False, True]:
        label = "sorted" if sorted_days else "chronological"
        tr_in = benchmarks.with_sorted_windows(tr) if sorted_days else tr
        va_in = benchmarks.with_sorted_windows(va) if sorted_days else va
        best = None
        for weight_decay in LINEAR_QR_WEIGHT_DECAYS:
            torch.manual_seed(SEED)
            model = benchmarks.LinearQuantileModel(63, 3, tr["statics"].shape[1], "dist")
            model.start_from_data(start_quantiles)
            history, best_epoch = train.train_model(model, tr_in, va_in, "A", "dist",
                                                    LINEAR_QR_LEARNING_RATE, max_epochs=10,
                                                    seed=SEED, weight_decay=weight_decay,
                                                    log=lambda message: None)
            val_loss = min(h["val_loss"] for h in history)
            if best is None or val_loss < best[0]:
                best = (val_loss, weight_decay, best_epoch,
                        train.predict(model, va_in, "A", "dist"))
        log(f"  linear quantile regression ({label}): chosen weight decay {best[1]}, "
            f"best epoch {best[2]}")
        chosen["linear_qr"][label] = {"weight_decay": best[1], "epochs": best[2]}
        add_distribution(f"Linear QR, {label}", best[3])

    log("--- mean, validation 1991-1995 (squared error of the relative return)")
    forecasts = mean_benchmark_forecasts(cfg, panel, tr, va, train_candidates, log=log,
                                         chosen=chosen)
    zero_loss = train.score(forecasts["zero"], va, "mean")
    zero_mse = monthly_mean(zero_loss, va["month"])
    log(f"{'zero forecast':28s} MSE {zero_mse:.6f}   (rank IC undefined: no ranking)")
    realised = va["relative_return"].numpy()

    for name, forecast in forecasts.items():
        loss = train.score(forecast, va, "mean")
        losses[name] = loss
        if name == "zero":
            continue
        r2 = 1 - monthly_mean(loss, va["month"]) / zero_mse
        # the rank IC is always measured on the forecast itself, as for the networks
        rank_ic = metrics.rank_ic_by_month(forecast, realised, va["month"]).mean()
        log(f"{name:28s} R2 {100 * r2:+.3f}%   mean rank IC {rank_ic:+.4f}")

    np.savez_compressed(out_dir / "validation_losses.npz", rows=va["rows"], month=va["month"],
                        **{k.replace(" ", "_").replace(",", ""): v for k, v in losses.items()})
    # average monthly validation loss of each benchmark: the best one per target is the
    # benchmark of primary test 3
    summary = pd.DataFrame({"benchmark": list(losses),
                            "val_loss": [monthly_mean(v, va["month"]) for v in losses.values()]})
    summary.to_csv(out_dir / "validation_summary.csv", index=False)
    (out_dir / "chosen_penalties.json").write_text(json.dumps(chosen, indent=2))
    return losses


def mean_benchmark_forecasts(cfg, panel, tr, va, train_candidates, log=print, chosen=None):
    """Forecasts of every mean-target benchmark on the validation rows, in return units.

    Each signal is turned into a forecast by a pooled linear regression on the training
    years; the two ridge regressions choose their penalty on the validation years. All are
    trained on the raw relative return, not winsorised, as the networks are.
    chosen  if a dict is given, the chosen ridge penalties are written into it.
    """
    X = panel["X"]
    train_windows_all = np.asarray(X[train_candidates])
    val_windows = np.asarray(X[va["rows"]])
    tr_target = panel["meta"]["y_month_xs"].to_numpy()[train_candidates]
    forecasts = {"zero": np.zeros(len(va["rows"]))}

    signals = {
        "reversal": benchmarks.reversal_signal,
        "MAX": benchmarks.max_signal,
        "CRO": benchmarks.cro_signal,
    }
    for name, function in signals.items():
        s_train = function(train_windows_all)
        s_val = function(val_windows)
        forecasts[name] = benchmarks.calibrate_signal(s_train, tr_target, s_val)

    daily = load_daily(cfg)
    ff = pd.read_parquet(cfg.ff_daily)
    months = panel["meta"]["month"].to_numpy()
    f_train = benchmarks.factor_windows_for(months[train_candidates], panel["month_days"],
                                            daily["days"], ff)
    f_val = benchmarks.factor_windows_for(va["month"], panel["month_days"], daily["days"], ff)
    s_train = benchmarks.ivol_signal(train_windows_all, f_train)
    s_val = benchmarks.ivol_signal(val_windows, f_val)
    forecasts["IVOL"] = benchmarks.calibrate_signal(s_train, tr_target, s_val)

    for sorted_days in [False, True]:
        label = "sorted" if sorted_days else "chronological"
        f_tr = benchmarks.flat_features(tr, sorted_days)
        f_va = benchmarks.flat_features(va, sorted_days)
        y_tr = tr["relative_return"].numpy()
        best = None
        for alpha in RIDGE_ALPHAS:
            forecast = benchmarks.ridge_forecast(f_tr, y_tr, f_va, alpha)
            loss = monthly_mean(train.score(forecast, va, "mean"), va["month"])
            if best is None or loss < best[0]:
                best = (loss, alpha, forecast)
        log(f"  ridge ({label}): chosen alpha {best[1]}")
        forecasts[f"Ridge, {label}"] = best[2]
        if chosen is not None:
            chosen["ridge_alpha"][label] = best[1]
    return forecasts


# ============================================================ tuning

def run_id_for(target, version, size, learning_rate, seed, prefix="tune"):
    return f"{prefix}_{target}_{version}_h{size}_lr{learning_rate:g}_s{seed}"


def run_tuning(cfg, log=print):
    runs_dir = cfg.cache / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = runs_dir / "ledger.csv"
    done = set(pd.read_csv(ledger_path)["run_id"]) if ledger_path.exists() else set()

    panel, scales, tr, va, _ = development_data(cfg)
    start_quantiles = features.unconditional_quantiles(tr)
    log(f"training stock-months {len(tr['rows']):,}, validation {len(va['rows']):,}, "
        f"volatility floor {scales.vol_floor[63]:.5f}")

    for target in TARGETS:
        for size in SIZES:
            for learning_rate in LEARNING_RATES:
                for version in VERSIONS:
                    run_id = run_id_for(target, version, size, learning_rate, SEED)
                    if run_id in done:
                        continue
                    family = "deepsets" if version == "S" else "lstm"
                    arm = "A" if version == "S" else version
                    model = make_model(family, size, tr["statics"].shape[1], target,
                                       seed=SEED)
                    model.head.start_from_data(start_quantiles, 0.0)
                    log(f"=== {run_id}  ({count_parameters(model):,} parameters)")
                    started = time.time()
                    history, best_epoch = train.train_model(
                        model, tr, va, arm, target, learning_rate,
                        max_epochs=20, patience=3, seed=SEED, log=log)
                    torch.save(model.state_dict(), runs_dir / f"{run_id}.pt")
                    row = {
                        "run_id": run_id, "target": target, "version": version,
                        "size": size, "learning_rate": learning_rate, "seed": SEED,
                        "parameters": count_parameters(model), "best_epoch": best_epoch,
                        "epochs_run": len(history),
                        "val_loss": min(h["val_loss"] for h in history),
                        "minutes": round((time.time() - started) / 60, 1),
                        "history": json.dumps(history),
                    }
                    pd.DataFrame([row]).to_csv(ledger_path, mode="a", index=False,
                                               header=not ledger_path.exists())
                    log(f"    best epoch {best_epoch}, val loss {row['val_loss']:.6g}, "
                        f"{row['minutes']} min")


def choose_settings(ledger, target, tolerance=0.005):
    """Pick the final settings from the tuning ledger, with the rule fixed in advance.

    1. A, B and D share one size and one learning rate (so that only the order differs):
       for each (size, learning rate) we average their validation losses, and keep the
       best learning rate for each size.
    2. The small size (32) is kept unless the large one (64) is more than 0.5% better.
       This is a preference for the simpler model, not a statistical test.
    3. DeepSets uses the same size tier (so it has as many parameters as the LSTM) and its
       own best learning rate.
    4. Training length: every version keeps its own best epoch at the chosen setting.
       All versions had the same budget (at most 20 epochs) and the same stopping rule
       (stop after 3 epochs without improvement), but they do not learn at the same speed,
       so forcing one common number of epochs would favour one of them. These numbers are
       chosen on the validation years only and then frozen for the walk-forward refits.
    """
    runs = ledger[ledger["target"] == target]
    lstm = runs[runs["version"].isin(["A", "B", "D"])]
    average = lstm.groupby(["size", "learning_rate"])["val_loss"].mean()

    best_per_size = {}
    for size in sorted(lstm["size"].unique()):
        losses_of_size = average.loc[size]
        best_lr = losses_of_size.idxmin()
        best_per_size[size] = (losses_of_size.min(), best_lr)

    small, large = min(best_per_size), max(best_per_size)
    if best_per_size[small][0] <= (1 + tolerance) * best_per_size[large][0]:
        size = small
    else:
        size = large
    learning_rate = best_per_size[size][1]

    epochs = {}
    for version in ["A", "B", "D"]:
        run = lstm[(lstm["version"] == version) & (lstm["size"] == size)
                   & (lstm["learning_rate"] == learning_rate)]
        epochs[version] = int(run["best_epoch"].iloc[0])

    deepsets = runs[(runs["version"] == "S") & (runs["size"] == size)]
    best_deepsets = deepsets.loc[deepsets["val_loss"].idxmin()]
    epochs["S"] = int(best_deepsets["best_epoch"])

    return {
        "target": target,
        "size": int(size),
        "lstm_learning_rate": float(learning_rate),
        "deepsets_learning_rate": float(best_deepsets["learning_rate"]),
        "epochs": epochs,
    }


def run_s21_epochs(cfg, log=print):
    """The number of epochs of S21 (DeepSets on the last 21 days, distribution only).

    S21 is not in the tuning grid: it takes DeepSets' size and learning rate for the
    distribution (size 32, 3e-4) and, like every other version, its own best epoch on the
    validation years (at most 20 epochs, stop after 3 without improvement). One fit.
    """
    runs_dir = cfg.cache / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = runs_dir / "ledger.csv"
    run_id = run_id_for("dist", "S21", 32, 3e-4, SEED)
    if ledger_path.exists() and run_id in set(pd.read_csv(ledger_path)["run_id"]):
        return
    panel, scales, tr, va, _ = development_data(cfg, window_length=21)
    model = make_model("deepsets", 32, tr["statics"].shape[1], "dist", seed=SEED)
    model.head.start_from_data(features.unconditional_quantiles(tr), 0.0)
    log(f"=== {run_id}  ({count_parameters(model):,} parameters)")
    started = time.time()
    history, best_epoch = train.train_model(model, tr, va, "A", "dist", 3e-4,
                                            max_epochs=20, patience=3, seed=SEED, log=log)
    torch.save(model.state_dict(), runs_dir / f"{run_id}.pt")
    row = {"run_id": run_id, "target": "dist", "version": "S21", "size": 32,
           "learning_rate": 3e-4, "seed": SEED, "parameters": count_parameters(model),
           "best_epoch": best_epoch, "epochs_run": len(history),
           "val_loss": min(h["val_loss"] for h in history),
           "minutes": round((time.time() - started) / 60, 1), "history": json.dumps(history)}
    pd.DataFrame([row]).to_csv(ledger_path, mode="a", index=False,
                               header=not ledger_path.exists())
    log(f"    best epoch {best_epoch}, val loss {row['val_loss']:.6g}, {row['minutes']} min")


# ============================================================ static MLP (diagnostic)

def run_static_mlp(cfg, log=print):
    """The static MLP on both targets and both learning rates: 4 small fits.

    It is a diagnostic, not part of the tuning grid: it tells us how much of the networks'
    skill comes from the order-free static summaries alone. Same data, same budget and same
    stopping rule as the networks; written to the same ledger with version 'M'.
    """
    runs_dir = cfg.cache / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = runs_dir / "ledger.csv"
    done = set(pd.read_csv(ledger_path)["run_id"]) if ledger_path.exists() else set()

    panel, scales, tr, va, _ = development_data(cfg)
    start_quantiles = features.unconditional_quantiles(tr)
    for target in TARGETS:
        for learning_rate in LEARNING_RATES:
            run_id = run_id_for(target, "M", 0, learning_rate, SEED, prefix="static")
            if run_id in done:
                continue
            model = make_model("static", 0, tr["statics"].shape[1], target, seed=SEED)
            model.head.start_from_data(start_quantiles, 0.0)
            log(f"=== {run_id}  ({count_parameters(model):,} parameters)")
            started = time.time()
            history, best_epoch = train.train_model(
                model, tr, va, "A", target, learning_rate,
                max_epochs=20, patience=3, seed=SEED, log=log)
            torch.save(model.state_dict(), runs_dir / f"{run_id}.pt")
            row = {
                "run_id": run_id, "target": target, "version": "M", "size": 0,
                "learning_rate": learning_rate, "seed": SEED,
                "parameters": count_parameters(model), "best_epoch": best_epoch,
                "epochs_run": len(history),
                "val_loss": min(h["val_loss"] for h in history),
                "minutes": round((time.time() - started) / 60, 1),
                "history": json.dumps(history),
            }
            pd.DataFrame([row]).to_csv(ledger_path, mode="a", index=False,
                                       header=not ledger_path.exists())
            log(f"    best epoch {best_epoch}, val loss {row['val_loss']:.6g}, "
                f"{row['minutes']} min")


# ============================================================ rank IC (mean target)

# The paired comparisons reported for the rank IC: (richer, restricted, what it measures).
RANK_IC_COMPARISONS = [
    ("A", "D", "order of any kind"),
    ("A", "B", "order within the 21-day blocks"),
    ("B", "D", "which 21-day block each day is in"),
    ("A", "Ridge, chronological", "non-linear sequence model over a linear one"),
    ("DeepSets", "static MLP", "the set of days over the static summaries"),
]


def network_forecast(cfg, run_id, family, size, target, version, number_of_static_inputs, va):
    """Load a saved network and forecast the validation rows.

    B and D are averaged over 16 shuffles, as they will be in the test period (the
    deployed forecast). A, DeepSets and the static MLP read the windows as they are.
    """
    model = make_model(family, size, number_of_static_inputs, target, seed=SEED)
    model.load_state_dict(torch.load(cfg.cache / "runs" / f"{run_id}.pt"))
    return train.predict(model, va, version, target, number_of_shuffles=16)


def mean_validation_forecasts(cfg, log=print):
    """The deployed mean forecasts of every network and benchmark on the validation rows.

    The networks use the settings chosen by `choose_settings` on the squared error.
    Returns (forecasts, panel, va), with forecasts a dict name -> array in return units.
    """
    panel, scales, tr, va, train_candidates = development_data(cfg)
    n_static = tr["statics"].shape[1]
    ledger = pd.read_csv(cfg.cache / "runs" / "ledger.csv")
    chosen = choose_settings(ledger, "mean")
    log(f"chosen settings (squared error): {chosen}")

    forecasts = {}
    for version in ["A", "B", "D"]:
        run_id = run_id_for("mean", version, chosen["size"], chosen["lstm_learning_rate"], SEED)
        forecasts[version] = network_forecast(cfg, run_id, "lstm", chosen["size"], "mean",
                                              version, n_static, va)
    run_id = run_id_for("mean", "S", chosen["size"], chosen["deepsets_learning_rate"], SEED)
    forecasts["DeepSets"] = network_forecast(cfg, run_id, "deepsets", chosen["size"], "mean",
                                             "A", n_static, va)
    static_runs = ledger[(ledger["target"] == "mean") & (ledger["version"] == "M")]
    best_static = static_runs.loc[static_runs["val_loss"].idxmin()]
    forecasts["static MLP"] = network_forecast(cfg, best_static["run_id"], "static", 0, "mean",
                                               "A", n_static, va)
    forecasts.update(mean_benchmark_forecasts(cfg, panel, tr, va, train_candidates, log=log))
    return forecasts, panel, va


def run_rank_ic(cfg, log=print):
    """Rank IC of every mean-target model on the validation years (a secondary metric).

    The rank IC is never used to choose anything. All models are scored on the same
    validation stock-months. Writes three tables to cache/checks/.
    """
    out_dir = cfg.cache / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts, panel, va = mean_validation_forecasts(cfg, log=log)

    realised = va["relative_return"].numpy()
    zero_mse = monthly_mean(realised ** 2, va["month"])
    monthly_ic, summary = {}, []
    for name, forecast in forecasts.items():
        monthly_ic[name] = metrics.rank_ic_by_month(forecast, realised, va["month"])
        r2 = 1 - monthly_mean(train.score(forecast, va, "mean"), va["month"]) / zero_mse
        summary.append({"model": name, "r2_pct": 100 * r2,
                        **metrics.summarise_rank_ic(monthly_ic[name])})
    summary = pd.DataFrame(summary)

    pairs = []
    for richer, restricted, meaning in RANK_IC_COMPARISONS:
        pairs.append({"richer": richer, "restricted": restricted, "measures": meaning,
                      **metrics.compare_rank_ic(monthly_ic[restricted], monthly_ic[richer])})
    pairs = pd.DataFrame(pairs)

    summary.to_csv(out_dir / "rank_ic_validation.csv", index=False)
    pairs.to_csv(out_dir / "rank_ic_pairs_validation.csv", index=False)
    pd.DataFrame(monthly_ic).to_csv(out_dir / "rank_ic_monthly_validation.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log("--- rank IC, validation 1991-1995 (one seed; B and D averaged over 16 shuffles)")
        log(summary.round(4).to_string(index=False))
        log("--- paired monthly IC differences (richer minus restricted)")
        log(pairs.round(4).to_string(index=False))
    return summary, pairs


def run_deciles(cfg, log=print):
    """Top-minus-bottom decile portfolios of every mean forecaster, validation years.

    Each month, stocks are sorted into ten groups on the forecast; we buy the top decile and
    sell the bottom one for the next month, equal- and value-weighted (market value at the
    forecast date). Returns are next month's actual returns, delisting returns included.
    Reported: the average monthly return of each leg and of long-short, its Newey-West t,
    the annualised Sharpe ratio, the alpha against FF5 + momentum, the turnover and the
    return after 10 bp per dollar traded. Descriptive, like the rank IC.
    """
    out_dir = cfg.cache / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts, panel, va = mean_validation_forecasts(cfg, log=log)
    meta = panel["meta"].iloc[va["rows"]]
    realised = meta["y_month"].to_numpy()
    market_cap = meta["cap"].to_numpy()
    permno = meta["permno"].to_numpy()
    months = np.asarray(va["month"])

    # FF5 + momentum compounded over each target month (the month after the forecast date)
    forecast_dates = meta.groupby("month")["date"].first()
    factors = backtests.monthly_factors(pd.read_parquet(cfg.ff_daily),
                                        forecast_dates + pd.offsets.MonthBegin(1))
    factors.index = forecast_dates.index

    rows = []
    for name, forecast in forecasts.items():
        if name == "zero":
            continue                  # every stock has the same forecast: no deciles
        for weighting in ["equal", "value"]:
            returns, weights = backtests.decile_portfolios(forecast, realised, months,
                                                           market_cap, weighting)
            monthly_turnover = backtests.turnover(weights, permno)
            alpha = backtests.factor_alpha(returns["long_short"].to_numpy(),
                                           factors.loc[returns.index])
            rows.append({"model": name, "weighting": weighting,
                         "long": returns["long"].mean(), "short": returns["short"].mean(),
                         **backtests.summary(returns["long_short"],
                                             monthly_turnover=monthly_turnover),
                         "turnover": monthly_turnover,
                         "alpha_monthly": alpha["alpha_monthly"], "alpha_t": alpha["t_stat"]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "deciles_validation.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log("--- top-minus-bottom decile portfolios, validation 1991-1995 (monthly, decimals)")
        log(table.round(4).to_string(index=False))
    return table


# ============================================================ check of the mean target

def run_mean_scaling_check(cfg, log=print):
    """Done once, before tuning: does training on the raw (not winsorised) relative return,
    with one common output scale, cause optimisation problems?

    We train the chronological LSTM (size 32) at both learning rates in two ways:
        main      raw target, forecast = common scale x network output
        old       target winsorised at 1%/99% each month, forecast = volatility x output
    Both are scored on the raw validation target. We look at the training curve, the
    gradient norms and how often the gradient is clipped, and the validation R2.
    """
    out_dir = cfg.cache / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    panel, scales, tr, va, _ = development_data(cfg)
    meta = panel["meta"]
    zero_mse = monthly_mean(train.score(np.zeros(len(va["rows"])), va, "mean"), va["month"])

    old = dict(tr)
    old["relative_return"] = torch.tensor(features.winsorised_target(
        meta["y_month_xs"].to_numpy(), meta["month"].to_numpy(), tr["rows"]),
        dtype=torch.float32)
    old["mean_scale"] = tr["out_scale"].clone()
    va_old = dict(va)
    va_old["mean_scale"] = va["out_scale"].clone()

    results = []
    for learning_rate in LEARNING_RATES:
        for name, train_data, val_data in [("main", tr, va), ("old", old, va_old)]:
            model = make_model("lstm", 32, tr["statics"].shape[1], "mean", seed=SEED)
            model.head.start_from_data(None, 0.0)
            log(f"=== mean target, {name}, learning rate {learning_rate:g}")
            started = time.time()
            history, best_epoch = train.train_model(model, train_data, val_data, "A", "mean",
                                                    learning_rate, max_epochs=20, patience=3,
                                                    seed=SEED, log=log)
            for h in history:
                results.append({"setup": name, "learning_rate": learning_rate, **h,
                                "val_r2_pct": 100 * (1 - h["val_loss"] / zero_mse),
                                "best_epoch": best_epoch,
                                "minutes": round((time.time() - started) / 60, 1)})
            pd.DataFrame(results).to_csv(out_dir / "mean_scaling.csv", index=False)
    return pd.DataFrame(results)


if __name__ == "__main__":
    # optional: --config <file>, to run on another data build (e.g. the one that goes to 2025)
    args = sys.argv[1:]
    config_path = None
    if "--config" in args:
        i = args.index("--config")
        config_path = Path(args[i + 1])
        del args[i:i + 2]
    cfg = load_config(config_path)
    stage = args[0] if args else "tune"
    log_file = open(cfg.cache / f"{stage}.log", "a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if stage == "benchmarks":
        run_benchmarks(cfg, log=log)
    elif stage == "tune":
        run_tuning(cfg, log=log)
    elif stage == "static":
        run_static_mlp(cfg, log=log)
    elif stage == "s21":
        run_s21_epochs(cfg, log=log)
    elif stage == "meancheck":
        run_mean_scaling_check(cfg, log=log)
    elif stage == "rankic":
        run_rank_ic(cfg, log=log)
    elif stage == "deciles":
        run_deciles(cfg, log=log)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
