"""Load CRSP daily returns and Fama-French factors into dense day-by-stock arrays.

Outputs, written to <cache>/daily/:
    days.npy        trading days (datetime64[D]), the CRSP calendar
    permnos.npy     one column per PERMNO (int64)
    ret.npy         float32 [n_days, n_stocks]: daily total return, NaN when there is none.
                    A delisting return sits on the delisting day (or the next trading day
                    if CRSP dates it on a non-trading day).
    delist.parquet  one row per delisting: day index, whether CRSP has a delisting return,
                    and the delisting action and reason (used later for missing returns)
    month_end.parquet  one row per (month-end day, PERMNO) with the security's attributes
                    on that day, used to decide eligibility point in time
    mkt.npy, rf.npy  float32 [n_days]: FF market return (Mkt-RF + RF) and risk-free rate

Drafted with the help of Claude Code.
"""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from .config import Config

MONTH_END_COLS = [
    "SecurityType", "SecuritySubType", "ShareType", "USIncFlg",
    "PrimaryExch", "TradingStatusFlg", "ConditionalType",
]


def export_ff_from_duckdb(cfg: Config) -> pd.DataFrame:
    """Optional: copy the FF daily factors from a DuckDB view (set under [sources]) to parquet."""
    src = cfg.sources
    con = duckdb.connect(src["ff_duckdb"], read_only=True)
    ff = con.execute(
        f"select date, mkt_rf, smb, hml, rmw, cma, mom, rf from {src['ff_view']} order by date"
    ).fetchdf()
    ff["date"] = pd.to_datetime(ff["date"])
    cfg.ff_daily.parent.mkdir(parents=True, exist_ok=True)
    ff.to_parquet(cfg.ff_daily, index=False)
    return ff


def build_daily_arrays(cfg: Config, start: str = "1970-01-01", end: str = "2000-12-31") -> dict:
    out = cfg.cache / "daily"
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    src = cfg.crsp_daily.as_posix()

    # 1. Deduplicate (PERMNO, day). The duplicated keys in this file carry identical returns,
    #    so which copy is kept does not matter for returns.
    con.execute(f"""
        create temp table d as
        select PERMNO, DlyCalDt, DlyRet, abs(DlyPrc) as prc, DlyCap * 1000.0 as cap,
               DlyDelFlg, {", ".join(MONTH_END_COLS)}, DelActionType, DelReasonType
        from read_parquet('{src}')
        where DlyCalDt between '{start}' and '{end}'
        qualify row_number() over (partition by PERMNO, DlyCalDt, DlyDelFlg) = 1
    """)
    n_raw = con.execute(
        f"select count(*) from read_parquet('{src}') where DlyCalDt between '{start}' and '{end}'"
    ).fetchone()[0]
    n_dedup = con.execute("select count(*) from d").fetchone()[0]

    # 2. Calendar = days with ordinary (non-delisting) rows. Stock index = every PERMNO.
    days = con.execute(
        "select distinct DlyCalDt from d where DlyDelFlg = 'N' order by 1"
    ).fetchnumpy()["DlyCalDt"].astype("datetime64[D]")
    permnos = con.execute("select distinct PERMNO from d order by 1").fetchnumpy()["PERMNO"]
    stock_of = pd.Series(np.arange(len(permnos)), index=permnos)

    # 3. Ordinary daily returns into the dense matrix.
    reg = con.execute(
        "select PERMNO, DlyCalDt, DlyRet from d where DlyDelFlg = 'N' and DlyRet is not null"
    ).fetchnumpy()
    ret = np.full((len(days), len(permnos)), np.nan, dtype=np.float32)
    di = np.searchsorted(days, reg["DlyCalDt"].astype("datetime64[D]"))
    si = stock_of.loc[reg["PERMNO"]].to_numpy()
    ret[di, si] = reg["DlyRet"].astype(np.float32)
    del reg

    # 4. Delisting rows. Their security attributes are blank in CIZ, so the action and reason
    #    come from the PERMNO's last ordinary row.
    dl = con.execute("""
        select x.PERMNO as permno, x.DlyCalDt as delist_date, x.DlyRet as delist_ret,
               l.DelActionType as action, l.DelReasonType as reason, l.PrimaryExch as exch
        from d x
        left join (
            select PERMNO, DelActionType, DelReasonType, PrimaryExch from d
            where DlyDelFlg = 'N'
            qualify row_number() over (partition by PERMNO order by DlyCalDt desc) = 1
        ) l using (PERMNO)
        where x.DlyDelFlg = 'Y'
    """).fetchdf()
    dl["day"] = np.searchsorted(days, dl["delist_date"].to_numpy().astype("datetime64[D]"), "left")
    dl = dl[dl["day"] < len(days)].copy()  # delistings dated after the sample end are dropped
    dl["stock"] = stock_of.loc[dl["permno"]].to_numpy()
    dl["ret_present"] = dl["delist_ret"].notna()
    has = dl["ret_present"].to_numpy()
    d_i, s_i = dl["day"].to_numpy()[has], dl["stock"].to_numpy()[has]
    r_dl = dl["delist_ret"].to_numpy()[has].astype(np.float32)
    prev = ret[d_i, s_i]
    # If an ordinary return already sits on that day, compound the two.
    ret[d_i, s_i] = np.where(np.isnan(prev), r_dl, (1 + prev) * (1 + r_dl) - 1)

    # 5. Month-end attributes, from ordinary rows on the last trading day of each month.
    cal = pd.Series(days.astype("datetime64[ns]"))
    month_end_days = cal.groupby(cal.dt.to_period("M")).max().to_numpy().astype("datetime64[D]")
    con.register("me_days", pd.DataFrame({"DlyCalDt": month_end_days.astype("datetime64[ns]")}))
    me = con.execute(f"""
        select PERMNO as permno, d.DlyCalDt as date, prc, cap, {", ".join(MONTH_END_COLS)}
        from d join me_days using (DlyCalDt)
        where DlyDelFlg = 'N'
    """).fetchdf()
    me["day"] = np.searchsorted(days, me["date"].to_numpy().astype("datetime64[D]"))
    me["stock"] = stock_of.loc[me["permno"]].to_numpy()

    # 6. Market and risk-free rate from Fama-French, aligned to the CRSP calendar.
    ff = pd.read_parquet(cfg.ff_daily)
    ff = ff.set_index(pd.to_datetime(ff["date"]).dt.normalize())
    ff = ff.reindex(pd.DatetimeIndex(days.astype("datetime64[ns]")))
    mkt = (ff["mkt_rf"] + ff["rf"]).to_numpy(np.float32)
    rf = ff["rf"].to_numpy(np.float32)

    np.save(out / "days.npy", days)
    np.save(out / "permnos.npy", permnos)
    np.save(out / "ret.npy", ret)
    np.save(out / "mkt.npy", mkt)
    np.save(out / "rf.npy", rf)
    dl.to_parquet(out / "delist.parquet", index=False)
    me.to_parquet(out / "month_end.parquet", index=False)

    report = {
        "rows_raw": int(n_raw),
        "rows_after_dedup": int(n_dedup),
        "duplicates_dropped": int(n_raw - n_dedup),
        "trading_days": int(len(days)),
        "first_day": str(days[0]),
        "last_day": str(days[-1]),
        "permnos": int(len(permnos)),
        "returns_filled": int(np.isfinite(ret).sum()),
        "delistings": int(len(dl)),
        "delistings_with_return": int(dl["ret_present"].sum()),
        "delistings_missing_return": int((~dl["ret_present"]).sum()),
        "month_end_rows": int(len(me)),
        "ff_days_missing": int(np.isnan(mkt).sum()),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def load_daily(cfg: Config) -> dict:
    d = cfg.cache / "daily"
    return {
        "days": np.load(d / "days.npy"),
        "permnos": np.load(d / "permnos.npy"),
        "ret": np.load(d / "ret.npy", mmap_mode="r"),
        "mkt": np.load(d / "mkt.npy"),
        "rf": np.load(d / "rf.npy"),
        "delist": pd.read_parquet(d / "delist.parquet"),
        "month_end": pd.read_parquet(d / "month_end.parquet"),
    }
