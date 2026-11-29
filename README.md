# Set or Sequence?

**Does the order of daily stock returns contain predictive information?**

Advanced Data Analytics project, HEC Lausanne, autumn 2026.

Volatility, skewness, reversal and extreme-return signals summarise the distribution of a stock's past returns and ignore the order in which they happened. This project asks whether that order adds anything. The same LSTM is trained on four versions of each 63-day window of US stock returns: chronological, shuffled within each month, with the months reordered, and fully shuffled. DeepSets is the permutation-invariant comparison. The models forecast the distribution of next month's daily returns (quantiles) and next month's return.

## Setup

Python 3.13 (x64).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Data

CRSP is licensed and is not included in this repository. Copy `config.example.toml` to `config.local.toml` and point it at your own files:

- the CRSP daily stock file in CIZ format (see `wrds/README.md` for the extract);
- the Fama-French daily factors (five factors and momentum, from the Ken French data library).

Built data goes to `cache/`, which is not tracked.

## Layout

```
src/sos/          package
  config.py       paths from config.local.toml
  data.py         CRSP daily returns and FF factors as day x stock arrays
  universe.py     monthly eligible universe
  windows.py      63-day input windows and next-month targets
  perms.py        the four permutation arms
  models.py       LSTM and DeepSets
  losses.py       quantile loss, QLIKE
  train.py        training loop
  benchmarks.py   historical simulation, EWMA, HAR, linear models, return signals
  metrics.py      forecast comparison and inference
  backtests.py    VaR backtests and portfolios
  sim.py          simulated panels
notebooks/        one notebook per stage, run in order
data/sim/         simulated panels (public)
wrds/             description of the CRSP extract
```

## Status

Work in progress. Stages 01 and 02 (data and windows) are done.
