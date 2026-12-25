# Research decision log

Changes to the research design since the first plan, the alternatives that were tried or considered, and why each was kept or dropped. Choices that never changed are described in the paper's method section. Every entry up to the freeze was decided before the test period (1996 onwards) was read; the last section lists what was done after the read.

## Data rules (29 Nov 2026)

| Decision | Instead of | Why |
|---|---|---|
| Drop the 22 stock-months whose next month has a delisting without a CRSP delisting return | Imputing Shumway's -30% | No assumption about a value we do not observe. The price and size filters already exclude almost all such stocks |
| No minimum number of days in the target month | Requiring 15 days | That rule would have removed 2,279 stock-months, 2,220 of them delistings with a return (mostly mergers): a survivorship bias |
| Keep stale-price windows; drop only the 34 windows with zero volatility | Filtering on the share of zero-return days | No arbitrary threshold. Results are broken down by decade, price band and zero-return share instead |
| DeepSets pools with the mean and the max | Mean only | A single extreme day survives pooling |
| Eleven quantile levels, including 2.5% and 97.5% | Nine levels | To read expected shortfall at the Basel level (later dropped, see 21 Dec) |
| Not adopted from an external critique: a shorter horizon, high-low and volume inputs, DeepSets with a days-ago feature, a Student-t likelihood, a longer embargo, more architectures | | They change the question, are missing before 1990 (high-low), let the set model rebuild the order (days-ago), or add nothing to identification (architectures) |

## Protocol review (21 Dec 2026)

| Decision | Instead of | Why |
|---|---|---|
| Walk-forward test: tune on 1973-1990, validate on 1991-1995, test 1996-2025 in six 5-year blocks, refitting on an expanding window with frozen settings | A single split with models frozen at 2000 | Every choice is still made once on 1973-1995, but each test block is forecast by models trained on all data available at that time |
| If CRSP after 2000 is not available, test on 1996-2000 only | Splicing Compustat daily prices after 2000 | No new data checks, and delisting returns are kept |
| Missing days: excluded from DeepSets' pooling; entered as (0, 0, 0) in the LSTM; the number of missing days is a static input | Setting missing returns to zero with a flag | A real zero return and a missing day must look different, and the shuffled LSTM and DeepSets get the same information |
| Training sample of 150,000 stock-months with the same number from every month | A 30% random sample | A random sample gives more weight to months with more stocks, while the evaluation weights every month equally |
| Quantile head starts at the training sample's quantiles | Default initialisation | Otherwise every gap starts far too wide and the first epochs are spent shrinking them |
| DeepSets width chosen to match the LSTM's parameter count | A fixed width of 64 | Removes "DeepSets was smaller" as an explanation |
| A, B and D share one size and one learning rate | Tuning each version separately | Only the information differs between versions |
| Two more simulated worlds: a mean that depends on the last days, and volatility set by the oldest month | Only iid and GARCH | Checks that the mean model and long memory can be learned at all |
| AdamW, gradient clipping at 1 with the norms logged, forget-gate bias of 1, no dropout | Adam only | Standard choices at no cost |
| Newey-West with 6 lags (3 and 12 as checks) | 3 lags | Monthly losses move with market volatility, so their autocorrelation can last longer |
| Sorted benchmarks sort each day's (stock, market) pair together | Not specified | Sorting the two separately would break each day's pair |
| VaR checked with hit rates and month-block intervals | Kupiec and Christoffersen tests | Christoffersen's test assumes a forecast updated every day; ours is updated once a month |
| Dropped: expected shortfall, volatility read from the quantiles, the inverse-variance sizing portfolio, and version C (months reordered) | All were planned | Eleven quantiles do not pin down expected shortfall; the rest costs time the deadline does not allow |
| Earnings days kept, no audit of announcement dates | An audit | Coverage before the mid-1980s is expected to be thin (not checked) and it would cost a day |
| Not done: a DeepSets model that knows each day's block, and training on a GPU | Planned "if time allows" | Time did not allow |

## Simulation check and changes before tuning (21-22 Dec 2026)

| Decision | Instead of | Why, and the evidence |
|---|---|---|
| Learning rates 3e-4 and 1e-3 | 1e-3 and 3e-3 | At 3e-3 the chronological LSTM got worse after the first epoch in the simulation, which would bias the comparison against A |
| Early stopping on any improvement in validation loss (patience 3) | Requiring a 0.1% improvement | The threshold stopped training too early in the simulation; the effects we measure are tenths of a percent |
| The window's 11 quantiles become static inputs for every model | No quantile statics | In the iid world, A lost to D by 0.26% without them and by 0.13% (t = -2.8) with them. The remaining gap is reported, not used to adjust results |
| Log price removed from the inputs; share of zero-return days added | Log price as an input | The zero-return share carries the tick-size information directly; nominal price drifts with splits and decimalisation. Price bands stay in the breakdowns |
| Mean target: the raw relative return, forecast = one common scale (0.0936) x network output | Target winsorised at 1%/99% each month, forecast = volatility x output | Training and evaluation then use the same loss on the same target. A check before tuning found no instability and no clipped steps; best validation R2 0.46% against 0.49%, within epoch-to-epoch noise |
| A static MLP (the head on the 15 statics only) as a diagnostic, 4 small fits | No such model | Shows how much of the networks' skill comes from the order-free statics alone |
| A 21-day DeepSets model (S21), distribution only | Only 63-day models | Separates "the last month as a set" from "the whole window as a set". Everything it reads uses only the last 21 days (unit test) |
| Validation windows of B and D shuffled once with a fixed seed | A new shuffle at every epoch | Every epoch and every candidate is judged on the same windows |
| Each version keeps its own best epoch, frozen for the refits | One common number of epochs | Same budget and stopping rule, but the versions do not learn at the same speed |
| Size 32 unless 64 is more than 0.5% better | Picking the lowest loss | A preference for the simpler model, fixed before tuning |
| One seed in tuning, two in the test refits | Three seeds | Computing time |

## Tuning (22 Dec 2026)

| Result | What we do with it |
|---|---|
| Size 32 for both targets: size 64 was 0.06% worse on the distribution and only 0.01% better on the mean | Keep 32, as the rule says |
| On the distribution, A beats D only at the chosen setting; D beats A at the other three | Report it as a selection effect. The test with two seeds decides |

## Secondary measures added before the test read (22 Dec 2026)

| Decision | Instead of | Why |
|---|---|---|
| Monthly rank IC of the mean forecasts as a secondary metric: mean, SD, ICIR, share of positive months, Newey-West t, bootstrap interval, and paired monthly differences for five pairs | R2 only | R2 of a few tenths of a percent does not show whether a forecast ranks stocks correctly. The IC chooses nothing and is outside the Holm family |
| IC computed on the deployed forecasts (2 seeds, 16 shuffles for B and D); a constant forecast has an undefined IC | IC of single fits; zero for a constant forecast | The forecasts we would actually use. A constant forecast cannot rank stocks |
| Version B is described as "shuffled within 21-day blocks" | "Shuffled within each month" | The blocks are counted back from the forecast date, so they are not calendar months |
| Decile portfolios reported on the validation years | Only on the test | Descriptive. They showed that much of A's mean signal is the reversal of the last week's returns, partly bid-ask bounce |

## Test-period data (23 Dec 2026)

| Decision | Instead of | Why |
|---|---|---|
| CRSP daily for 2001-2025 added, joined to the 1970-2000 file from 2001 onwards | Testing on 1996-2000 only | The two downloads are identical on 1995-2000, so the source does not change at the join. The panel now has 1,273,877 stock-months, with target months from February 1973 to December 2025 |
| Stocks sorted by PERMNO within each month when the panel is built | The order returned by the database | That order changed at every build, and the training sample is drawn by row position, so the same seed could give another sample. The values are the same. Tuning used the earlier, unsorted panel, which is kept; the test refits use the sorted one |

## Corrections after an outside review, and the walk-forward (23 Dec 2026)

| Decision | Instead of | Why |
|---|---|---|
| The size percentile is ranked among the stocks whose past window qualifies, before the filters on next month | Ranked after dropping the stocks with no return next month or a delisting without a return | Those two filters are future outcomes, so another stock's future could move this stock's size feature. It changed 63,403 of 1,273,877 values, in 34 of 635 months, by at most 0.1 percentile point. The networks were not retuned for a change this small |
| Ties in the sorted benchmarks are broken by the market return | A stable sort, which kept tied days in date order | Tied stock returns (zero-return days, mostly) kept their date order, and their market returns then still showed it. Now the sorted input depends only on the set of days (unit test with ties). The penalties were chosen again on the validation years and did not change; the sorted linear QR's validation loss went from 0.16658 to 0.16664 |
| VaR hit rate: the average of the monthly hit rates | The rate pooled over all stock-days | The bootstrap interval was for the average of monthly rates. Point estimate and interval now describe the same number, and every month counts the same, as in the loss comparisons |
| S21 trains for 7 epochs | | One validation fit at DeepSets' setting (size 32, learning rate 3e-4), with the same rule as the other versions (its best epoch, at most 20, stop after 3 without improvement) |
| Linear QR trains for 2 epochs in the refits (both versions), the epoch at which it was best on the validation years | Choosing the epoch again in each refit | Nothing may be chosen on test data |
| Primary test 3 compares A with the static MLP (distribution) and with the chronological ridge (mean) | Leaving the static MLP out of the benchmarks, which would have made it the sorted linear QR for the distribution | Each pair is the best network and the best benchmark on the validation years, with the static MLP counted as a benchmark (decided at the freeze). For the distribution it is the strongest benchmark (0.16645 against 0.16664 for the sorted linear QR); for the mean the ridge is better than it (MSE 0.010046 against 0.010060). A against the sorted linear QR is still reported, outside the Holm family |
| One training sample per block (seed 1729), shared by the two seeds 1729 and 2026 | A new sample for each seed | The two seeds then only change the starting weights, the order of the mini-batches and the shuffles, as within tuning |
| The development runs from now on (benchmark refit, S21, dry run) use the 1970-2025 build, restricted to target months up to 1995 | The 1970-2000 build | Same stock-months up to 1995, with both panel fixes. The tuning ledger stays as it was run |
| Run folders of the walk-forward record a fingerprint of the settings, the data and the commit, and refuse to mix them | | An interrupted run can restart, but never combine forecasts made with other settings, data or code |

## Freeze (23 Dec 2026)

The settings of the test are frozen in `src/sos/walkforward.py` (`FROZEN`), and the test is run once from the tagged commit.

Set aside for later, as diagnostics computed from the saved forecasts: VaR checks, rank IC, decile portfolios, and a skip-a-day robustness check for the deciles (holding from the second trading day).

## After the test read (23-25 Dec 2026)

The test was run once from the tagged commit (23 Dec, about 4 hours) and scored once. Nothing below changes a model, a setting or a primary test.

| Decision | Instead of | Why |
|---|---|---|
| Skip-a-day deciles: each stock's first valid return of the target month is dropped, delisting returns are kept, a stock with no return left is left out that month, and the factors leave out the first trading day too | Dropping the first calendar trading day for every stock | If a stock did not trade on day 1, its first return covers that day and would keep the bounce. A stock that delisted on day 1 cannot be bought at that close, which is known at that close (585 of 763,048 stock-months) |
| Gains by five-year block, the share of months won, and the gains without March 2020 and without the five months with the largest gains | | Suggested by an outside review after the read, to show where the gains come from. Descriptive only: the main results keep every month |
| The aggregate tables of the test go into `results/` (losses, tests, monthly losses, diagnostics) | Keeping them only in `cache/` | The paper's tables and figures can be checked without CRSP. The saved forecasts stay out: they are at the stock level |
| No inverse-variance position sizing | The sizing exercise of the first outline | It was not in the frozen method. VaR and the decile portfolios already show how the forecasts can be used |
