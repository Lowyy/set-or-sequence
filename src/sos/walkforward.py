"""The out-of-sample test: walk-forward refits over 1996-2025, then the scores and the tests.

The test years are cut into six blocks of five years. Before each block, every model is
trained again from scratch on all the years before it (an expanding window) and then
forecasts every stock-month of the block. Nothing is chosen during the test: the sizes,
learning rates, numbers of epochs, benchmark penalties and the pairs of the primary tests were
fixed on the validation years and are written in FROZEN below.

    block   training target months   forecast target months
    1       1973-1995                1996-2000
    2       1973-2000                2001-2005
    ...
    6       1973-2020                2021-2025

What each refit may use. The last training target month of a block is the December before the
block. Its return is known at the end of that December, which is the first forecast date of
the block, so every training label is known when the forecasts are made (checked in code).
The scaling numbers (volatility floor, market scale, standardisation, mean-forecast scale) and
the starting quantiles of the head are estimated again on each block's own training sample.
The validation years 1991-1995 are in the training window of the first block: their outcomes
are known by then and nothing is chosen with them any more. In the same way, the test years of
a block join the training window of the later blocks.

Everything is saved as it goes, under <cache>/walkforward/<run name>/:
    run_info.json                 the settings, a fingerprint of the data, the code version
    ledger.csv                    one line per finished fit
    block_<years>/scales.json     the scaling numbers of the block (from its training sample)
    block_<years>/train_rows.npy  the training sample
    block_<years>/<fit>.pt, .npz  checkpoint and forecasts of each network fit
    block_<years>/benchmarks.npz  forecasts of the benchmarks
    results/                      losses, primary tests, forecasts of all models
A fit whose forecasts are saved is skipped, so an interrupted run restarts where it stopped.
A folder made with other settings, another data build or another commit is refused.

    python -m sos.walkforward dryrun --config <file>   # small rehearsal, development years only
    python -m sos.walkforward test --config <file>     # the real test, once FROZEN_ON is set
    python -m sos.walkforward score test --config <file>

Drafted with the help of Claude Code.
"""

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import benchmarks, features, metrics, train
from .config import ROOT, load_config
from .data import load_daily
from .losses import pinball_loss, trapezoid_level_weights
from .models import make_model
from .windows import load_panel

# ============================================================ the frozen settings
#
# Chosen on the validation years (1991-1995) and fixed before the test is read. The test
# refuses to run while FROZEN_ON is None.

FROZEN_ON = "2026-12-23"

FROZEN = {
    "first_training_year": 1973,
    "test_blocks": [[1996, 2000], [2001, 2005], [2006, 2010], [2011, 2015], [2016, 2020],
                    [2021, 2025]],
    # a month-balanced sample of this size from the training window, as in tuning
    "training_sample_size": 150_000,
    "sample_seed": 1729,
    # every network is fitted with both seeds and the two forecasts are averaged
    "seeds": [1729, 2026],
    "shuffles_at_prediction": 16,
    "networks": {
        "dist": {
            "A": {"family": "lstm", "size": 32, "learning_rate": 3e-4, "epochs": 15},
            "B": {"family": "lstm", "size": 32, "learning_rate": 3e-4, "epochs": 8},
            "D": {"family": "lstm", "size": 32, "learning_rate": 3e-4, "epochs": 12},
            "S": {"family": "deepsets", "size": 32, "learning_rate": 3e-4, "epochs": 8},
            "S21": {"family": "deepsets", "size": 32, "learning_rate": 3e-4, "epochs": 7},
            "M": {"family": "static", "size": 0, "learning_rate": 1e-3, "epochs": 13},
        },
        "mean": {
            "A": {"family": "lstm", "size": 32, "learning_rate": 1e-3, "epochs": 5},
            "B": {"family": "lstm", "size": 32, "learning_rate": 1e-3, "epochs": 3},
            "D": {"family": "lstm", "size": 32, "learning_rate": 1e-3, "epochs": 4},
            "S": {"family": "deepsets", "size": 32, "learning_rate": 1e-3, "epochs": 3},
            "M": {"family": "static", "size": 0, "learning_rate": 1e-3, "epochs": 3},
        },
    },
    "linear_qr": {"learning_rate": 3e-3,
                  "chronological": {"weight_decay": 10.0, "epochs": 2},
                  "sorted": {"weight_decay": 0.01, "epochs": 2}},
    "ridge_alpha": {"chronological": 1.0, "sorted": 10.0},
    # (target, restricted, richer): a positive gain means the richer forecast is better.
    # Test 3 of each target: the best network against the best benchmark, both by their
    # validation loss. Networks: A, B, D, DeepSets, S21. Benchmarks: those of section 3.6,
    # the static MLP included (decided at the freeze). It is the best one for the
    # distribution; for the mean, the chronological ridge is better than it.
    "primary_tests": [
        ["dist", "D", "A"], ["dist", "B", "A"], ["dist", "M", "A"],
        ["mean", "D", "A"], ["mean", "B", "A"], ["mean", "Ridge_chronological", "A"],
    ],
    # reported without the Holm correction
    "secondary_comparisons": [
        ["dist", "D", "B"], ["dist", "S21", "S"], ["dist", "LinQR_sorted", "A"],
        ["dist", "M", "S"],
        ["mean", "D", "B"], ["mean", "M", "A"], ["mean", "M", "S"],
    ],
}

DIST_BENCHMARKS = ["HS63", "HS21", "FHS", "HAR", "LinQR_chronological", "LinQR_sorted"]
MEAN_BENCHMARKS = ["zero", "reversal", "MAX", "CRO", "IVOL", "Ridge_chronological",
                   "Ridge_sorted"]


def undecided(settings, where=""):
    """The places in the settings that are still None (not decided yet)."""
    if isinstance(settings, dict):
        items = settings.items()
    elif isinstance(settings, list):
        items = enumerate(settings)
    else:
        return [where] if settings is None else []
    found = []
    for key, value in items:
        found += undecided(value, f"{where}/{key}")
    return found


def dry_run_settings():
    """The frozen settings, made small: two blocks inside the development years (1991-1993 and
    1994-1995), a sample of 20,000 and one epoch per fit. Same code path as the test."""
    settings = copy.deepcopy(FROZEN)
    settings["test_blocks"] = [[1991, 1993], [1994, 1995]]
    settings["training_sample_size"] = 20_000
    for models in settings["networks"].values():
        for s in models.values():
            s["epochs"] = 1
    for label in ["chronological", "sorted"]:
        settings["linear_qr"][label]["epochs"] = 1
        if settings["linear_qr"][label]["weight_decay"] is None:
            settings["linear_qr"][label]["weight_decay"] = 1.0
        if settings["ridge_alpha"][label] is None:
            settings["ridge_alpha"][label] = 1.0
    if settings["networks"]["dist"]["S21"]["epochs"] is None:
        settings["networks"]["dist"]["S21"]["epochs"] = 1
    for test in settings["primary_tests"]:
        if test[1] is None:
            test[1] = "LinQR_sorted" if test[0] == "dist" else "Ridge_chronological"
            test[2] = "A"
    return settings


# ============================================================ fingerprints and folders

def settings_fingerprint(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def data_fingerprint(cfg, panel):
    """A short hash of the panel: the stock-months, their inputs and their targets."""
    h = hashlib.sha256()
    h.update((cfg.cache / "panel" / "report.json").read_bytes())
    meta = panel["meta"]
    for column in ["permno", "date", "size_pct", "y_month", "y_month_xs"]:
        h.update(np.ascontiguousarray(meta[column].to_numpy()).tobytes())
    h.update(np.asarray(panel["X"]).tobytes())
    h.update(np.asarray(panel["Y_next"]).tobytes())
    return h.hexdigest()[:16]


def code_version():
    """The commit the code runs from, and the files of the package changed since that commit
    (recorded, so we can see later whether any of them is used by the walk-forward)."""
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "src"],
                                capture_output=True, text=True, check=True).stdout
        changed = [line[3:] for line in status.splitlines()]
        return {"commit": commit, "uncommitted_files_in_src": changed}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "uncommitted_files_in_src": ["unknown"]}


def open_run_folder(cfg, panel, run_name, settings):
    """Create the run folder, or check that an existing one was made with exactly the same
    settings, data and code. Mixing them would silently combine incompatible forecasts."""
    folder = cfg.cache / "walkforward" / run_name
    info = {"settings_fingerprint": settings_fingerprint(settings),
            "data_fingerprint": data_fingerprint(cfg, panel),
            "code": code_version(),
            "settings": settings}
    info_path = folder / "run_info.json"
    if info_path.exists():
        saved = json.loads(info_path.read_text())
        for key in ["settings_fingerprint", "data_fingerprint"]:
            if saved[key] != info[key]:
                raise SystemExit(f"{folder} was made with another {key.split('_')[0]} "
                                 f"({saved[key]} vs {info[key]}). Use a new run name.")
        if saved["code"]["commit"] != info["code"]["commit"]:
            raise SystemExit(f"{folder} was started from commit {saved['code']['commit']}, "
                             f"this is {info['code']['commit']}. Use a new run name.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        info["created"] = time.strftime("%Y-%m-%d %H:%M")
        info_path.write_text(json.dumps(info, indent=2))
    return folder


def save_npz(path, **arrays):
    """Write under a temporary name first: a half-written file never looks finished."""
    unfinished = path.with_name(path.name + ".unfinished")
    with open(unfinished, "wb") as f:
        np.savez(f, **arrays)
    os.replace(unfinished, path)


# ============================================================ one block

def check_labels_are_known(meta, train_rows, test_rows):
    """The last training target month must not end after the month of the first forecast
    date of the block, so every training label is known when the forecasts are made."""
    forecast_month = pd.to_datetime(meta["date"]).dt.to_period("M").to_numpy()
    last_label_month = (forecast_month[train_rows] + 1).max()
    first_forecast_month = forecast_month[test_rows].min()
    if not last_label_month <= first_forecast_month:
        raise ValueError(f"training label {last_label_month} is not known at the first "
                         f"forecast date ({first_forecast_month})")


def block_sample(meta, settings, first_year):
    """The training rows of the block starting in `first_year` (target months before it)."""
    candidates = features.rows_between(meta, settings["first_training_year"], first_year - 1)
    sample = features.sample_equal_per_month(meta, candidates,
                                             settings["training_sample_size"],
                                             seed=settings["sample_seed"])
    return candidates, sample


def run_block(cfg, panel, daily, ff, settings, first, last, folder, log):
    meta = panel["meta"]
    block_dir = folder / f"block_{first}_{last}"
    block_dir.mkdir(exist_ok=True)

    candidates, train_rows = block_sample(meta, settings, first)
    test_rows = features.rows_between(meta, first, last)
    check_labels_are_known(meta, candidates, test_rows)

    # The sample must come out the same on every restart (same seed, same panel).
    sample_path = block_dir / "train_rows.npy"
    if sample_path.exists():
        if not np.array_equal(np.load(sample_path), train_rows):
            raise SystemExit(f"the training sample of {block_dir.name} changed")
    else:
        np.save(sample_path, train_rows)

    scales = features.fit_scales(panel, train_rows)
    (block_dir / "scales.json").write_text(json.dumps(scales.__dict__, indent=2))
    log(f"=== block {first}-{last}: {len(candidates):,} training stock-months "
        f"(sample {len(train_rows):,}), {len(test_rows):,} to forecast")

    prepared = {}

    def data_for(window_length):
        if window_length not in prepared:
            prepared[window_length] = (
                features.prepare(panel, train_rows, scales, window_length),
                features.prepare(panel, test_rows, scales, window_length))
        return prepared[window_length]

    ids = {"rows": test_rows, "permno": meta["permno"].to_numpy()[test_rows],
           "date": meta["date"].to_numpy()[test_rows]}

    for target, models in settings["networks"].items():
        for name, s in models.items():
            for seed in settings["seeds"]:
                fit_id = f"{target}_{name}_s{seed}"
                if (block_dir / f"{fit_id}.npz").exists():
                    continue
                tr, te = data_for(21 if name == "S21" else 63)
                # only B and D are shuffled; S, S21 and M read the days as they are
                version = name if name in ("B", "D") else "A"
                model = make_model(s["family"], s["size"], tr["statics"].shape[1], target,
                                   seed=seed)
                model.head.start_from_data(features.unconditional_quantiles(tr), 0.0)
                started = time.time()
                history, _ = train.train_model(model, tr, None, version, target,
                                               s["learning_rate"], fixed_epochs=s["epochs"],
                                               seed=seed, log=lambda message: None)
                forecast = train.predict(model, te, version, target,
                                         number_of_shuffles=settings["shuffles_at_prediction"])
                torch.save(model.state_dict(), block_dir / f"{fit_id}.pt")
                save_npz(block_dir / f"{fit_id}.npz", forecast=forecast, **ids)
                minutes = round((time.time() - started) / 60, 2)
                append_ledger(folder, {"block": f"{first}-{last}", "fit": fit_id,
                                       "epochs": s["epochs"],
                                       "final_train_loss": history[-1]["train_loss"],
                                       "minutes": minutes})
                log(f"    {fit_id}: {s['epochs']} epochs, {minutes} min")

    if not (block_dir / "benchmarks.npz").exists():
        started = time.time()
        tr, te = data_for(63)
        forecasts = benchmark_forecasts(panel, daily, ff, settings, candidates, tr, te)
        save_npz(block_dir / "benchmarks.npz", **forecasts, **ids)
        log(f"    benchmarks: {round((time.time() - started) / 60, 2)} min")


def append_ledger(folder, row):
    path = folder / "ledger.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", index=False, header=not path.exists())


def benchmark_forecasts(panel, daily, ff, settings, candidates, tr, te):
    """Forecasts of every benchmark for the block, with the frozen penalties.

    As on the validation years: HAR and the signal regressions are fitted on every training
    stock-month; the linear quantile regressions and the ridges on the training sample."""
    meta = panel["meta"]
    X, Y_next = panel["X"], panel["Y_next"]
    train_windows = np.asarray(X[candidates])
    test_windows = np.asarray(X[te["rows"]])
    out = {}

    # --- distribution
    out["dist__HS63"] = benchmarks.historical_simulation(test_windows)
    out["dist__HS21"] = benchmarks.historical_simulation(test_windows, last_days=21)
    out["dist__FHS"] = benchmarks.filtered_historical_simulation(test_windows)
    har = benchmarks.HAR().fit(train_windows, np.asarray(Y_next[candidates]))
    out["dist__HAR"] = har.predict(test_windows)

    start_quantiles = features.unconditional_quantiles(tr)
    for label in ["chronological", "sorted"]:
        s = settings["linear_qr"][label]
        tr_in = benchmarks.with_sorted_windows(tr) if label == "sorted" else tr
        te_in = benchmarks.with_sorted_windows(te) if label == "sorted" else te
        torch.manual_seed(settings["sample_seed"])
        model = benchmarks.LinearQuantileModel(63, 3, tr["statics"].shape[1], "dist")
        model.start_from_data(start_quantiles)
        train.train_model(model, tr_in, None, "A", "dist", settings["linear_qr"]["learning_rate"],
                          fixed_epochs=s["epochs"], seed=settings["sample_seed"],
                          weight_decay=s["weight_decay"], log=lambda message: None)
        out[f"dist__LinQR_{label}"] = train.predict(model, te_in, "A", "dist")

    # --- mean
    target_train = meta["y_month_xs"].to_numpy()[candidates]
    out["mean__zero"] = np.zeros(len(te["rows"]))
    signals = {"reversal": benchmarks.reversal_signal, "MAX": benchmarks.max_signal,
               "CRO": benchmarks.cro_signal}
    for name, function in signals.items():
        out[f"mean__{name}"] = benchmarks.calibrate_signal(function(train_windows), target_train,
                                                         function(test_windows))
    months = meta["month"].to_numpy()
    f_train = benchmarks.factor_windows_for(months[candidates], panel["month_days"],
                                            daily["days"], ff)
    f_test = benchmarks.factor_windows_for(te["month"], panel["month_days"], daily["days"], ff)
    out["mean__IVOL"] = benchmarks.calibrate_signal(
        benchmarks.ivol_signal(train_windows, f_train), target_train,
        benchmarks.ivol_signal(test_windows, f_test))
    for label in ["chronological", "sorted"]:
        sorted_days = label == "sorted"
        out[f"mean__Ridge_{label}"] = benchmarks.ridge_forecast(
            benchmarks.flat_features(tr, sorted_days), tr["relative_return"].numpy(),
            benchmarks.flat_features(te, sorted_days), settings["ridge_alpha"][label])
    return out


def run(cfg, run_name, settings, log=print):
    panel = load_panel(cfg)
    last_year = max(last for _, last in settings["test_blocks"])
    target_years = (pd.to_datetime(panel["meta"]["date"]) + pd.offsets.MonthBegin(1)).dt.year
    if target_years.max() < last_year:
        raise SystemExit(f"this data build stops in {target_years.max()}, the run needs "
                         f"{last_year}. Use the config of the full build (--config).")
    folder = open_run_folder(cfg, panel, run_name, settings)
    daily = load_daily(cfg)
    ff = pd.read_parquet(cfg.ff_daily)
    for first, last in settings["test_blocks"]:
        run_block(cfg, panel, daily, ff, settings, first, last, folder, log)
    return folder


# ============================================================ scores and tests

def load_block_forecasts(block_dir, settings, meta, test_rows):
    """All forecasts of one block, networks averaged over the seeds. Every file must hold
    exactly the stock-months of the block, in the same order (checked on the identifiers)."""
    permno = meta["permno"].to_numpy()[test_rows]
    date = meta["date"].to_numpy()[test_rows]

    def check(saved, what):
        if not (np.array_equal(saved["rows"], test_rows)
                and np.array_equal(saved["permno"], permno)
                and np.array_equal(saved["date"], date)):
            raise ValueError(f"{what} in {block_dir.name} is not aligned with the block")

    forecasts = {"dist": {}, "mean": {}}
    for target, models in settings["networks"].items():
        for name in models:
            per_seed = []
            for seed in settings["seeds"]:
                saved = np.load(block_dir / f"{target}_{name}_s{seed}.npz")
                check(saved, f"{target}_{name}_s{seed}")
                per_seed.append(saved["forecast"])
            forecasts[target][name] = np.mean(per_seed, axis=0)
    saved = np.load(block_dir / "benchmarks.npz")
    check(saved, "benchmarks")
    for key in saved.files:
        if "__" in key:
            target, name = key.split("__")
            forecasts[target][name] = saved[key]
    return forecasts


def score(cfg, run_name, log=print):
    """Losses of every model on all forecast stock-months, the primary tests (Holm over six)
    and the secondary comparisons. Writes the tables and the forecasts to results/."""
    panel = load_panel(cfg)
    meta = panel["meta"]
    folder = cfg.cache / "walkforward" / run_name
    info = json.loads((folder / "run_info.json").read_text())
    settings = info["settings"]
    if info["data_fingerprint"] != data_fingerprint(cfg, panel):
        raise SystemExit("the data changed since this run was made")
    results = folder / "results"
    results.mkdir(exist_ok=True)

    losses = {"dist": {}, "mean": {}}
    extra = {"trapezoid": {}, "raw pinball": {}}
    all_forecasts = {"dist": {}, "mean": {}}
    months, rows = [], []
    for first, last in settings["test_blocks"]:
        block_dir = folder / f"block_{first}_{last}"
        test_rows = features.rows_between(meta, first, last)
        scales = features.Scales(**json.loads((block_dir / "scales.json").read_text()))
        # json turns the dict keys 63 and 21 into strings; turn them back into numbers
        for field in ["vol_floor", "log_vol_mean", "log_vol_std", "zero_share_mean",
                      "zero_share_std"]:
            setattr(scales, field, {int(k): v for k, v in getattr(scales, field).items()})
        te = features.prepare(panel, test_rows, scales, 63)
        forecasts = load_block_forecasts(block_dir, settings, meta, test_rows)
        months.append(te["month"])
        rows.append(test_rows)
        for target in ["dist", "mean"]:
            for name, forecast in forecasts[target].items():
                losses[target].setdefault(name, []).append(train.score(forecast, te, target))
                all_forecasts[target].setdefault(name, []).append(forecast)
                if target == "dist":
                    q = torch.as_tensor(forecast, dtype=torch.float32)
                    extra["trapezoid"].setdefault(name, []).append(pinball_loss(
                        q, te["next_days"], te["next_valid"], te["loss_divisor"],
                        trapezoid_level_weights()).numpy())
                    extra["raw pinball"].setdefault(name, []).append(
                        train.score(forecast, te, target, divide_by_volatility=False))

    months = np.concatenate(months)
    rows = np.concatenate(rows)
    for target in losses:
        for name in losses[target]:
            losses[target][name] = np.concatenate(losses[target][name])
            all_forecasts[target][name] = np.concatenate(all_forecasts[target][name])
    for kind in extra:
        for name in extra[kind]:
            extra[kind][name] = np.concatenate(extra[kind][name])

    # --- every model's average loss (each month counts the same)
    table = []
    for target in ["dist", "mean"]:
        zero = metrics.monthly_average(losses["mean"]["zero"], months).mean()
        for name, loss in losses[target].items():
            row = {"target": target, "model": name,
                   "loss": metrics.monthly_average(loss, months).mean()}
            if target == "dist":
                row["trapezoid"] = metrics.monthly_average(extra["trapezoid"][name], months).mean()
                row["raw_pinball"] = metrics.monthly_average(extra["raw pinball"][name],
                                                             months).mean()
            else:
                row["r2_pct"] = 100 * (1 - row["loss"] / zero)
            table.append(row)
    table = pd.DataFrame(table)

    # --- the six primary tests, Holm-corrected together
    def comparison(target, restricted, richer):
        result = metrics.compare(losses[target][restricted], losses[target][richer], months)
        for lags in [3, 12]:
            result[f"t_stat_lags{lags}"] = metrics.compare(
                losses[target][restricted], losses[target][richer], months, lags=lags,
                bootstrap=False)["t_stat"]
        return {"target": target, "richer": richer, "restricted": restricted, **result}

    primary = pd.DataFrame([comparison(*test) for test in settings["primary_tests"]])
    primary["p_holm"] = metrics.holm(primary["p_value"].to_numpy())
    secondary = pd.DataFrame([comparison(*c) for c in settings["secondary_comparisons"]])

    monthly = pd.DataFrame({f"{target} {name}": metrics.monthly_average(loss, months)
                            for target in losses for name, loss in losses[target].items()})

    table.to_csv(results / "losses.csv", index=False)
    primary.to_csv(results / "primary_tests.csv", index=False)
    secondary.to_csv(results / "secondary_comparisons.csv", index=False)
    monthly.to_csv(results / "monthly_losses.csv")
    for target in ["dist", "mean"]:
        save_npz(results / f"forecasts_{target}.npz", rows=rows, month=months,
                 permno=meta["permno"].to_numpy()[rows], date=meta["date"].to_numpy()[rows],
                 **all_forecasts[target])
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log(table.round(6).to_string(index=False))
        log(primary.round(4).to_string(index=False))
        log(secondary.round(4).to_string(index=False))
    return table, primary, secondary


if __name__ == "__main__":
    args = sys.argv[1:]
    config_path = None
    if "--config" in args:
        i = args.index("--config")
        config_path = Path(args[i + 1])
        del args[i:i + 2]
    cfg = load_config(config_path)
    command = args[0] if args else ""

    if command == "dryrun":
        name, settings = "dryrun", dry_run_settings()
        if max(last for _, last in settings["test_blocks"]) > 1995:
            raise SystemExit("the dry run must stay inside the development years")
    elif command == "test":
        if FROZEN_ON is None or undecided(FROZEN):
            raise SystemExit(f"the settings are not frozen yet: FROZEN_ON = {FROZEN_ON}, "
                             f"undecided: {undecided(FROZEN)}")
        name, settings = "test", FROZEN
    elif command == "score":
        name, settings = args[1], None
    else:
        raise SystemExit("usage: python -m sos.walkforward dryrun | test | score <run name>")

    (cfg.cache / "walkforward" / name).mkdir(parents=True, exist_ok=True)
    log_file = open(cfg.cache / "walkforward" / name / "log.txt", "a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    if command in ("dryrun", "test"):
        run(cfg, name, settings, log=log)
    if command in ("dryrun", "score"):
        score(cfg, name, log=log)
