"""Simulated panels where we know the answer, to check the method before using real data.

Each simulated stock has a daily return = beta * market + own return. Months are 21 days, and
the panel has exactly the same shape as the real one (63-day windows, next month as target),
so the same code runs on both.

Four worlds:
    iid       own returns are independent (Student-t). Order carries no information,
              so A and D should tie on both targets.
    garch     volatility clustering (GARCH(1,1)). Recent large moves mean higher risk next
              month, so A should beat D on the distribution, but the mean is zero, so they
              should tie on the mean.
    reversal  next month's expected return is minus half of the last 5 days' return.
              Only a model that knows which days are the last 5 can use it: A beats D on
              the mean.
    oldest    next month's volatility depends on the volatility of the OLDEST month of the
              window. This checks that the LSTM can remember 63 days back: A and B (which
              both know which month each day is in) should beat D on the distribution.

If a check fails, something is wrong in the pipeline, and we fix it before touching CRSP.
Run everything with:  python -m sos.sim

Drafted with the help of Claude Code.
"""

import time

import numpy as np
import pandas as pd

from . import features, metrics, train
from .config import load_config
from .models import QUANTILE_LEVELS, make_model

DAYS_PER_MONTH = 21
WINDOW = 63
MAX_NEXT = 23


def simulate_own_returns(world, n_stocks, n_days, stock_vol, rng):
    """Daily own (idiosyncratic) returns, shape (n_days, n_stocks)."""
    eps = np.zeros((n_days, n_stocks))

    if world == "iid":
        df = 5
        t_draws = rng.standard_t(df, size=(n_days, n_stocks)) / np.sqrt(df / (df - 2))
        eps = stock_vol * t_draws

    elif world == "garch":
        # sigma2[d] = omega + alpha * eps[d-1]^2 + beta * sigma2[d-1]
        alpha, beta = 0.08, 0.90
        omega = stock_vol ** 2 * (1 - alpha - beta)      # long-run variance = stock_vol^2
        df = 6
        sigma2 = stock_vol ** 2 * np.ones(n_stocks)
        previous = np.zeros(n_stocks)
        burn_in = 250
        for d in range(n_days + burn_in):
            sigma2 = omega + alpha * previous ** 2 + beta * sigma2
            shock = rng.standard_t(df, size=n_stocks) / np.sqrt(df / (df - 2))
            previous = np.sqrt(sigma2) * shock
            if d >= burn_in:
                eps[d - burn_in] = previous

    elif world == "reversal":
        kappa = 0.5
        noise = stock_vol * rng.standard_normal((n_days, n_stocks))
        eps = noise.copy()
        n_months = n_days // DAYS_PER_MONTH
        for j in range(1, n_months):
            last_month = slice((j - 1) * DAYS_PER_MONTH, j * DAYS_PER_MONTH)
            last_five_days_return = eps[last_month][-5:].sum(axis=0)
            drift_per_day = -kappa * last_five_days_return / DAYS_PER_MONTH
            this_month = slice(j * DAYS_PER_MONTH, (j + 1) * DAYS_PER_MONTH)
            eps[this_month] = noise[this_month] + drift_per_day

    elif world == "oldest":
        # The volatility of month j depends on the realised volatility of month j - 3.
        n_months = n_days // DAYS_PER_MONTH
        for j in range(n_months):
            if j < 3:
                month_vol = stock_vol * np.exp(0.3 * rng.standard_normal(n_stocks))
            else:
                old = eps[(j - 3) * DAYS_PER_MONTH:(j - 2) * DAYS_PER_MONTH]
                old_rms = np.sqrt(np.mean(old ** 2, axis=0))
                month_vol = (stock_vol * (old_rms / stock_vol) ** 0.8
                             * np.exp(0.3 * rng.standard_normal(n_stocks)))
            days = slice(j * DAYS_PER_MONTH, (j + 1) * DAYS_PER_MONTH)
            eps[days] = month_vol * rng.standard_normal((DAYS_PER_MONTH, n_stocks))
    else:
        raise ValueError(f"unknown world {world!r}")
    return eps


def simulate_panel(world, n_stocks=500, n_months=150, seed=0):
    """A panel with the same keys as windows.load_panel()."""
    rng = np.random.default_rng(seed)
    n_days = (n_months + 3) * DAYS_PER_MONTH

    stock_vol = np.exp(np.log(0.02) + 0.35 * rng.standard_normal(n_stocks))
    beta = rng.uniform(0.5, 1.5, n_stocks)
    size_pct = rng.uniform(0, 1, n_stocks)            # a static input with no information
    market = 0.01 * rng.standard_normal(n_days)
    own = simulate_own_returns(world, n_stocks, n_days, stock_vol, rng)
    returns = (market[:, None] * beta[None, :] + own).astype(np.float32)

    X, Y, metas, market_windows = [], [], [], []
    for m in range(n_months):
        window = slice(m * DAYS_PER_MONTH, m * DAYS_PER_MONTH + WINDOW)
        target = slice(m * DAYS_PER_MONTH + WINDOW, m * DAYS_PER_MONTH + WINDOW + DAYS_PER_MONTH)
        x = returns[window].T                          # (n_stocks, 63)
        y = np.full((n_stocks, MAX_NEXT), np.nan, dtype=np.float32)
        y[:, :DAYS_PER_MONTH] = returns[target].T
        month_return = np.prod(1 + returns[target].T, axis=1) - 1
        X.append(x)
        Y.append(y)
        market_windows.append(market[window].astype(np.float32))
        metas.append(pd.DataFrame({
            "month": m,
            "date": pd.Timestamp("2001-01-31") + pd.offsets.MonthEnd(m),
            "stock": np.arange(n_stocks),
            "size_pct": size_pct,
            "sigma_win": np.std(x, axis=1, ddof=1).astype(np.float32),
            "y_month": month_return.astype(np.float32),
        }))
    meta = pd.concat(metas, ignore_index=True)
    meta["y_month_xs"] = meta["y_month"] - meta.groupby("month")["y_month"].transform("mean")
    return {"X": np.concatenate(X), "Y_next": np.concatenate(Y),
            "mkt_win": np.stack(market_windows), "meta": meta}


# Which models each world trains, and what we expect.
CHECKS = [
    # (world, target, versions,                    expectation)
    ("iid",      "dist", ["A", "D", "S"], "A and D tie"),
    ("iid",      "mean", ["A", "D", "S"], "A and D tie"),
    ("garch",    "dist", ["A", "D", "S"], "A beats D"),
    ("garch",    "mean", ["A", "D"],      "A and D tie"),
    ("reversal", "mean", ["A", "D", "S"], "A beats D"),
    ("oldest",   "dist", ["A", "B", "D"], "A and B beat D"),
]


def historical_simulation(panel, rows):
    """Benchmark: the 11 empirical quantiles of the window's own 63 returns."""
    windows = np.asarray(panel["X"][rows])
    return np.nanquantile(windows, QUANTILE_LEVELS, axis=1).T


def run_check(out_dir, hidden=32, learning_rate=1e-3, max_epochs=20, seed=0, log=print):
    """Train the models listed in CHECKS on each simulated world and compare A with the rest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_out = []
    panels = {}
    for world, target, versions, expectation in CHECKS:
        if world not in panels:
            panels[world] = simulate_panel(world, seed=seed)
        panel = panels[world]
        months = panel["meta"]["month"].to_numpy()
        train_rows = np.flatnonzero(months < 100)
        val_rows = np.flatnonzero((months >= 100) & (months < 120))
        test_rows = np.flatnonzero(months >= 120)

        scales = features.fit_scales(panel, train_rows)
        tr = features.prepare(panel, train_rows, scales)
        va = features.prepare(panel, val_rows, scales)
        te = features.prepare(panel, test_rows, scales)
        start_quantiles = features.unconditional_quantiles(tr)

        test_losses = {}
        for version in versions:
            family = "deepsets" if version == "S" else "lstm"
            number_of_static_inputs = tr["statics"].shape[1]
            model = make_model(family, hidden, number_of_static_inputs, target, seed=seed)
            model.head.start_from_data(start_quantiles, 0.0)
            arm = "A" if version == "S" else version
            started = time.time()
            log(f"--- {world} / {target} / {version}")
            history, best_epoch = train.train_model(model, tr, va, arm, target, learning_rate,
                                                    max_epochs=max_epochs, seed=seed, log=log)
            forecasts = train.predict(model, te, arm, target)
            test_losses[version] = train.score(forecasts, te, target)
            rows_out.append({"world": world, "target": target, "version": version,
                             "best_epoch": best_epoch, "minutes": (time.time() - started) / 60,
                             "test_loss": float(np.mean(test_losses[version]))})

        if target == "dist":
            hs = historical_simulation(panel, test_rows)
            test_losses["HS"] = train.score(hs, te, target)

        for other in test_losses:
            if other == "A":
                continue
            c = metrics.compare(test_losses[other], test_losses["A"], te["month"], lags=3,
                                bootstrap=False)
            rows_out.append({"world": world, "target": target, "version": f"A vs {other}",
                             "expectation": expectation, "gain_pct": c["gain_pct"],
                             "t_stat": c["t_stat"], "months": c["months"]})
        pd.DataFrame(rows_out).to_csv(out_dir / "sim_check.csv", index=False)
    return pd.DataFrame(rows_out)


if __name__ == "__main__":
    cfg = load_config()
    out = cfg.cache / "sim"
    out.mkdir(parents=True, exist_ok=True)
    log_file = open(out / "sim_check.log", "a", encoding="utf-8")

    def log(message):
        print(message, flush=True)
        log_file.write(message + "\n")
        log_file.flush()

    result = run_check(out, log=log)
    log(result.to_string())
