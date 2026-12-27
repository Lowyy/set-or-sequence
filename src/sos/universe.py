"""Monthly investable universe, decided with information available at each month-end.

A stock is eligible at month-end t if, on that day, it is:
    - a US-incorporated ordinary common share (SecurityType EQTY, SecuritySubType COM,
      ShareType NS, USIncFlg Y), so no ADRs, funds, units or REITs-as-trusts;
    - listed on NYSE, AMEX or NASDAQ (PrimaryExch N, A, Q), trading normally
      (TradingStatusFlg A, ConditionalType RW);
    - priced at $5 or more;
    - at least as large as the 20th percentile of NYSE eligible stocks that month.

The price and size floors remove microcaps, whose returns are dominated by bid-ask bounce
and which are too small to trade at any scale.

Drafted with the help of Claude Code.
"""

from __future__ import annotations

import pandas as pd

from .config import Config
from .data import load_daily

COMMON = dict(
    SecurityType="EQTY", SecuritySubType="COM", ShareType="NS", USIncFlg="Y",
    TradingStatusFlg="A", ConditionalType="RW",
)
EXCHANGES = ("N", "A", "Q")


def build_universe(cfg: Config, min_price: float = 5.0, nyse_pct: float = 0.20) -> pd.DataFrame:
    me = load_daily(cfg)["month_end"]

    common = pd.Series(True, index=me.index)
    for col, val in COMMON.items():
        common &= me[col] == val
    common &= me["PrimaryExch"].isin(EXCHANGES)
    common &= me["cap"].gt(0) & me["prc"].gt(0)
    u = me.loc[common, ["date", "day", "stock", "permno", "prc", "cap", "PrimaryExch"]].copy()
    u = u.rename(columns={"PrimaryExch": "exch"})

    nyse_bp = (
        u[u["exch"] == "N"].groupby("date")["cap"].quantile(nyse_pct).rename("nyse_bp")
    )
    u = u.join(nyse_bp, on="date")
    u["ok_price"] = u["prc"] >= min_price
    u["ok_size"] = u["cap"] >= u["nyse_bp"]
    u["eligible"] = u["ok_price"] & u["ok_size"]

    out = cfg.cache / "universe.parquet"
    u.to_parquet(out, index=False)
    return u
