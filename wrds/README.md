# CRSP extract

Source: WRDS, CRSP daily stock file in the CIZ format (the "v2" daily security file), all securities, downloaded as CSV and converted to parquet.

Period: 1970-01-02 to 2025-12-31, from two downloads: one for 1970 to 2000 and one for 1995 to 2025. They are identical on the years they share. `src/sos/join_crsp.py` joins them, using the second one only from 2001.

Columns used:

| Column | Use |
|---|---|
| PERMNO | security identifier |
| DlyCalDt | trading date |
| DlyRet | daily total return, including the delisting return on the delisting row |
| DlyPrc | price (absolute value; negative means a bid-ask midpoint) |
| DlyCap | market capitalisation, in thousands of dollars |
| DlyDelFlg | Y on the delisting row |
| SecurityType, SecuritySubType, ShareType | common-stock filter (EQTY, COM, NS) |
| USIncFlg | US incorporation (Y) |
| PrimaryExch | N (NYSE), A (AMEX), Q (NASDAQ) |
| TradingStatusFlg, ConditionalType | normal trading (A, RW) |
| DelActionType, DelReasonType | delisting type and reason |

Notes on the file:

- Some (PERMNO, date) pairs appear more than once with identical values. They are dropped; compounding them twice would double-count returns.
- Delisting rows have blank security fields, so eligibility is read from the ordinary rows.

Drafted with the help of Claude Code.
