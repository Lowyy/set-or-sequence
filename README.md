# Set or Sequence?

Does the order of daily stock returns contain predictive information?

My project for Advanced Data Analytics (HEC Lausanne, autumn 2026). I train the same LSTM on the last 63 daily returns of US stocks in three versions: in order, shuffled inside 21-day blocks, and fully shuffled. If the order matters, the chronological version should forecast next month better than the shuffled ones.

The recording (about 15 min) is on YouTube: https://www.youtube.com/watch?v=buflpH-TgxY

The paper is `paper/Set or Sequence.pdf`.

## Setup

Python 3.13 (x64):

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Data

CRSP is licensed (WRDS, through the university's subscription) and can't be redistributed, so it's not in the repo. You need:

- the CRSP daily stock file, CIZ format, 1970 to 2025 (`wrds/README.md` lists the columns). I downloaded it in two parts and joined them with `python -m sos.join_crsp <1970-2000.parquet> <1995-2025.zip> <joined.parquet>`;
- the Fama-French daily factors (5 factors and momentum, Ken French data library, public).

Copy `config.example.toml` to `config.local.toml` and put your paths in it. Everything built from CRSP goes to `cache/`, which is not tracked.

## Running it

The notebooks run in order, each one from top to bottom on a fresh kernel. Times are on my laptop (12-core CPU, no GPU):

| Notebook | What it does | Time |
|---|---|---|
| `01_data` | CRSP daily returns and the monthly universe | about 3 min |
| `02_windows` | 63-day windows and next-month targets | under 1 min |
| `03_simulation` | checks the method on simulated data | 30 to 60 min |
| `04_benchmarks` | benchmarks on the validation years | a few min |
| `05_train` | tuning results (the tuning itself runs from the terminal, several hours) | seconds |
| terminal | walk-forward test 1996-2025, scoring and diagnostics | about 4 hours |
| `06_test_read`, `07_diagnostics`, `08_figures` | test results, diagnostics, figures and tables of the paper | seconds |

The long runs, from a terminal (they restart where they stopped):

```
python -m pytest tests                  # unit tests
python -m sos.sim                       # simulation check
python -m sos.experiments benchmarks    # benchmarks, 1991-1995
python -m sos.experiments meancheck     # raw vs winsorised mean target, once before tuning
python -m sos.experiments tune          # tuning grid
python -m sos.experiments static        # static MLP
python -m sos.experiments s21           # epochs of the 21-day DeepSets
python -m sos.experiments rankic        # rank IC on the validation years
python -m sos.experiments deciles       # decile portfolios on the validation years
python -m sos.walkforward dryrun        # rehearsal inside 1991-1995
python -m sos.walkforward test          # the test (won't run until the settings are frozen)
python -m sos.walkforward score test    # losses and primary tests
python -m sos.diagnostics test          # diagnostics on the test forecasts
```

The tuning ran on an earlier build of the data (up to 2000), before two small fixes to the panel (see `docs/decision_log.md`), so a rerun draws a slightly different training sample and won't match the saved ledger exactly.

## Results

`results/` has the aggregate tables of the test, with no stock-level data, so notebooks 06 to 08 run without CRSP. With CRSP, the last three commands rebuild them and notebook 06 copies them into `results/`; it looks for them in `cache/full/`, so use `cache = "cache/full"` in the config for the 1970-2025 build. The frozen settings are in `src/sos/walkforward.py` (git tag `test-freeze`).

## Layout

```
src/sos/          the package, one module per step
  join_crsp.py    joins the two CRSP downloads
  data.py         daily returns and FF factors as day x stock arrays
  universe.py     monthly universe
  windows.py      63-day windows and next-month targets
  features.py     scaling and inputs of the networks
  perms.py        shuffling the days (versions A, B and D)
  models.py       LSTM, DeepSets and static MLP
  losses.py       pinball loss and squared error
  train.py        training loop and forecasts
  benchmarks.py   historical simulation, HAR, linear models, return signals
  metrics.py      monthly comparisons, Newey-West, bootstrap, Holm, rank IC
  experiments.py  benchmark and tuning runs
  walkforward.py  frozen settings, walk-forward refits and scoring
  backtests.py    VaR and portfolios
  diagnostics.py  diagnostics on the test forecasts
  sim.py          simulation check
  config.py       paths from config.local.toml
tests/            unit tests
notebooks/        one notebook per stage
results/          aggregate tables of the test
paper/            the paper and technical notes on the method (method.md)
wrds/             the CRSP extract
docs/             decision log
```
