"""Inputs (past windows) and targets (next month) for every eligible stock-month.

For an eligible stock at month-end t (trading-day index t):
    window   the stock's daily returns on days t-L+1 .. t (L = 63 by default), NaN if missing
    next     its daily returns on the trading days of the next calendar month, NaN-padded to 23
    y_month  next month's compounded return, delisting return included when CRSP has one

Stock-months are dropped when:
    - the window has fewer than `min_valid` returns (default 60 of 63);
    - the window has zero volatility (the price never moved; inputs are scaled by volatility).
      Windows with many zero-return days are kept and reported separately;
    - the stock delists during the next month and CRSP has no delisting return
      (no value is imputed);
    - there is no return at all in the next month.

The market return over the same days is stored once per month (it is the same for every stock).

Drafted with the help of Claude Code.
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd

from .config import Config
from .data import load_daily

MAX_NEXT = 23  # most trading days a calendar month can have


def size_percentile(market_cap, window_ok):
    """Percentile rank (0 to 1] of log market value among the stocks with window_ok = True.

    Only information known at the month-end goes in: the market values that day and whether
    each stock's past window qualifies. NaN for the stocks that are not ranked."""
    out = np.full(len(market_cap), np.nan)
    out[window_ok] = pd.Series(np.log(market_cap[window_ok])).rank(pct=True).to_numpy()
    return out


def build_panel(cfg: Config, window: int = 63, min_valid: int = 60,
                first_month: str = "1973-01") -> dict:
    daily = load_daily(cfg)
    days, ret, mkt = daily["days"], daily["ret"], daily["mkt"]
    u = pd.read_parquet(cfg.cache / "universe.parquet")
    u = u[u["eligible"]]

    # Month-end day indices, and for each the last trading day of the following month.
    me_days = np.sort(u["day"].unique())
    me_days = me_days[pd.to_datetime(days[me_days]) >= pd.Timestamp(first_month)]
    cal = pd.Series(days.astype("datetime64[ns]"))
    all_me = cal.groupby(cal.dt.to_period("M")).idxmax().to_numpy()  # every month-end day index
    next_me = dict(zip(all_me[:-1], all_me[1:]))
    me_days = np.array([t for t in me_days if t in next_me and t - window + 1 >= 0])

    dl = daily["delist"]
    dl_missing = dl.loc[~dl["ret_present"], ["stock", "day"]]

    X, Y, metas, mwin, mnext = [], [], [], [], []
    counts = dict(eligible=0, short_window=0, zero_vol=0, delist_no_return=0,
                  no_next_return=0, kept=0)
    for m, t in enumerate(me_days):
        tn = next_me[t]
        # Sort by stock: the database returns rows in a different order at each build, and the
        # training sample is drawn by row position, so the order has to be fixed.
        rows = u[u["day"] == t].sort_values("permno")
        s = rows["stock"].to_numpy()
        counts["eligible"] += len(s)

        xw = np.asarray(ret[t - window + 1: t + 1, s]).T  # (n, window)
        yn = np.asarray(ret[t + 1: tn + 1, s]).T          # (n, days in next month)
        n_valid = np.isfinite(xw).sum(1)
        n_next = np.isfinite(yn).sum(1)

        bad_dl = np.isin(
            s, dl_missing.loc[(dl_missing["day"] > t) & (dl_missing["day"] <= tn), "stock"]
        )
        short = n_valid < min_valid
        with warnings.catch_warnings():  # all-NaN rows (already flagged as short) warn here
            warnings.simplefilter("ignore", RuntimeWarning)
            zero_vol = ~short & ~(np.nanstd(xw, axis=1) > 0)
        no_next = n_next == 0
        keep = ~short & ~zero_vol & ~bad_dl & ~no_next

        # Size percentile among the stocks whose past window qualifies. It is computed before
        # the two filters on next month (delisting without a return, no return at all): those
        # are future outcomes, and another stock's future must not move this stock's feature.
        window_ok = ~short & ~zero_vol
        size_pct = size_percentile(rows["cap"].to_numpy(), window_ok)
        counts["short_window"] += int(short.sum())
        counts["zero_vol"] += int(zero_vol.sum())
        counts["delist_no_return"] += int((bad_dl & ~short & ~zero_vol).sum())
        counts["no_next_return"] += int((no_next & ~short & ~zero_vol & ~bad_dl).sum())
        counts["kept"] += int(keep.sum())

        xw, yn, r = xw[keep], yn[keep], rows[keep]
        pad = np.full((len(yn), MAX_NEXT), np.nan, dtype=np.float32)
        pad[:, : yn.shape[1]] = yn

        sigma = np.nanstd(xw, axis=1, ddof=1)
        y_month = np.nanprod(1 + yn, axis=1) - 1
        metas.append(pd.DataFrame({
            "month": m,
            "date": days[t],
            "day": t,
            "permno": r["permno"].to_numpy(),
            "stock": r["stock"].to_numpy(),
            "cap": r["cap"].to_numpy(),
            "prc": r["prc"].to_numpy(),
            "exch": r["exch"].to_numpy(),
            "size_pct": size_pct[keep],
            "log_prc": np.log(r["prc"].to_numpy()),
            "sigma_win": sigma.astype(np.float32),
            "n_valid": n_valid[keep],
            "zero_share": (xw == 0).mean(1).astype(np.float32),
            "n_next": n_next[keep],
            "y_month": y_month.astype(np.float32),
            "delisted_next": np.isin(
                r["stock"].to_numpy(),
                dl.loc[(dl["day"] > t) & (dl["day"] <= tn), "stock"],
            ),
        }))
        X.append(xw.astype(np.float32))
        Y.append(pad)
        mw = mkt[t - window + 1: t + 1]
        mn = np.full(MAX_NEXT, np.nan, dtype=np.float32)
        mn[: tn - t] = mkt[t + 1: tn + 1]
        mwin.append(mw)
        mnext.append(mn)

    meta = pd.concat(metas, ignore_index=True)
    # Next-month return in excess of that month's cross-sectional mean (the mean target).
    meta["y_month_xs"] = meta["y_month"] - meta.groupby("month")["y_month"].transform("mean")

    out = cfg.cache / "panel"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", np.concatenate(X))
    np.save(out / "Y_next.npy", np.concatenate(Y))
    np.save(out / "mkt_win.npy", np.stack(mwin).astype(np.float32))
    np.save(out / "mkt_next.npy", np.stack(mnext).astype(np.float32))
    np.save(out / "month_days.npy", me_days)
    meta.to_parquet(out / "meta.parquet", index=False)

    report = {"window": window, "min_valid": min_valid, "months": int(len(me_days)),
              "first": str(days[me_days[0]]), "last": str(days[me_days[-1]]), **counts}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def load_panel(cfg: Config) -> dict:
    d = cfg.cache / "panel"
    return {
        "X": np.load(d / "X.npy", mmap_mode="r"),
        "Y_next": np.load(d / "Y_next.npy", mmap_mode="r"),
        "mkt_win": np.load(d / "mkt_win.npy"),
        "mkt_next": np.load(d / "mkt_next.npy"),
        "month_days": np.load(d / "month_days.npy"),
        "meta": pd.read_parquet(d / "meta.parquet"),
    }
