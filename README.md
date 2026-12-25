# Set or Sequence?

**Does the order of daily stock returns contain predictive information?**

Advanced Data Analytics project, HEC Lausanne, autumn 2026.

Volatility, skewness, reversal and extreme-return signals summarise the distribution of a stock's past returns and ignore the order in which they happened. This project asks whether that order adds anything. The same LSTM is trained on three versions of each 63-day window of US stock returns: chronological, shuffled within 21-day blocks, and fully shuffled. DeepSets is the permutation-invariant comparison. The models forecast the distribution of next month's daily returns (quantiles) and next month's return.

## Setup

Python 3.13 (x64).

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Data

CRSP is licensed and is not included in this repository. You need:

- the CRSP daily stock file in CIZ format, 1970 to 2025 (see `wrds/README.md` for the extract). We downloaded it in two parts, 1970-2000 and 1995-2025, and joined them with `python -m sos.join_crsp <1970-2000.parquet> <1995-2025.zip> <joined.parquet>`;
- the Fama-French daily factors (five factors and momentum, from the Ken French data library) up to the end of 2025.

Copy `config.example.toml` to `config.local.toml` and point it at these files. Built data goes to `cache/`, which is not tracked. The `sos.experiments` and `sos.walkforward` commands below take `--config <file>` if you keep several data builds.

The development stages (04 and 05) only use target months up to 1995. Our tuning ran on an earlier build that stopped in 2000, made before two fixes to the panel (stocks sorted by PERMNO, and the size percentile ranked before the next-month filters). On the current build the stock-months are the same but the training sample drawn from them is slightly different, so a rerun of the tuning will not match the ledger exactly (see `docs/decision_log.md`).

## Running it

Stages, in order (each notebook runs from top to bottom on a fresh kernel):

| Stage | Notebook | What it does | Time on a laptop CPU |
|---|---|---|---|
| 1 | `01_data` | CRSP daily returns, universe | about 1 minute |
| 2 | `02_windows` | 63-day windows and next-month targets | under 1 minute |
| 3 | `03_simulation` | checks the method on simulated data | 30 to 60 minutes |
| 4 | `04_benchmarks` | benchmarks on the validation years | a few minutes |
| 5 | `05_train` | tuning on the validation years | several hours |
| 6 | terminal | walk-forward refits, the test and the diagnostics, 1996-2025 | about 4 hours (132 network fits) |
| 7 | `06_test_read`, `07_diagnostics`, `08_figures` | read the saved tables in `results/`: primary tests, diagnostics, figures for the paper | seconds |

The long runs can also be started from a terminal, and restart where they stopped:

```
python -m pytest tests                  # unit tests
python -m sos.sim                       # simulation check
python -m sos.experiments benchmarks    # benchmark scores, 1991-1995
python -m sos.experiments meancheck     # raw vs winsorised mean target, run once before tuning
python -m sos.experiments tune          # tuning grid
python -m sos.experiments static        # static-only MLP, a diagnostic
python -m sos.experiments s21           # number of epochs of the 21-day DeepSets (one fit)
python -m sos.experiments rankic        # rank IC of the mean models, a secondary metric
python -m sos.experiments deciles       # top-minus-bottom decile portfolios, secondary
python -m sos.walkforward dryrun        # rehearsal of the walk-forward inside 1991-1995
python -m sos.walkforward test          # the test (refuses to run until the settings are frozen)
python -m sos.walkforward score test    # losses and primary tests of the test
python -m sos.diagnostics test          # descriptive checks of the saved test forecasts
```

## Results

`results/` holds the aggregate tables of the test run: losses, primary and secondary tests, monthly losses and the diagnostics, with the record of the run (`run_info.json`: settings, data fingerprint and commit; `ledger.csv`: one line per fit). There is no stock-level data in them, so notebooks 06 to 08 run without CRSP. With CRSP, the three last commands above rebuild them in `cache/full/walkforward/test/results/` (add `--config cache/full/config.toml` if that is where the 1970-2025 build is), and notebook 06 copies them into `results/`. The test settings are frozen in `src/sos/walkforward.py` (git tag `test-freeze`).

## Layout

```
src/sos/          package
  config.py       paths from config.local.toml
  join_crsp.py    joins the two CRSP downloads into one file
  data.py         CRSP daily returns and FF factors as day x stock arrays
  universe.py     monthly eligible universe
  windows.py      63-day input windows and next-month targets
  features.py     scaling and tensors fed to the networks
  perms.py        shuffling the days: versions A, B and D
  models.py       LSTM, DeepSets and the static-only MLP
  losses.py       pinball loss and squared error
  train.py        training loop and forecasts
  benchmarks.py   historical simulation, filtered HS, HAR, linear models, return signals
  metrics.py      monthly loss comparisons, Newey-West, bootstrap, Holm, rank IC
  experiments.py  benchmark and tuning runs, with a ledger of finished fits
  walkforward.py  the frozen settings, the walk-forward refits, scores and primary tests
  backtests.py    VaR checks and portfolios
  diagnostics.py  quantile groups, VaR, rank IC and deciles on the test forecasts
  sim.py          simulated panels and the simulation check
tests/            unit tests
notebooks/        one notebook per stage, run in order
results/          aggregate tables of the test run (no stock-level data)
paper/            method notes and the figures of the paper
wrds/             description of the CRSP extract
```

## Status

Work in progress. Stages 01 to 05 run on the development years (1973-1995): simulation check, benchmarks and tuning. The walk-forward (06) is written and rehearsed inside 1991-1995; the test runs once the settings are frozen.
