# Set or Sequence? — Method, data and implementation (draft)

*Draft of sections 3–5 of the paper.*

---

## 3. Method

### 3.1 Question and design

For a stock $i$ at month-end $t$, let $x_{i,t} = (r_{i,t-L+1},\dots,r_{i,t})$ be its last $L = 63$ daily returns. Volatility, skewness, short-term reversal, MAX and similar characteristics are functions of the *set* of these returns, or of a few fixed positions in it. We ask whether the *order* of the returns carries predictive information beyond their set, for two targets:

1. **Distribution target.** Eleven quantiles of next month's daily returns, $\tau \in \mathcal{T} = \{0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99\}$.
2. **Mean target.** Next month's compounded return in excess of that month's cross-sectional average, $y_{i,t+1} = R_{i,t+1} - \frac{1}{n_{t+1}}\sum_j R_{j,t+1}$.

The design holds the model fixed and changes only the information the model can extract from the order. The same LSTM is trained on three versions of every window:

| Version | Treatment of the window | Information kept |
|---|---|---|
| A, chronological | none | full sequence |
| B, shuffled within 21-day blocks | days permuted within each block of 21 trading days; blocks counted back from $t$ | the set of returns in each block, and which block is which |
| D, fully shuffled | all 63 days permuted | the set of returns only |

A permutation always moves a whole day: the stock return, the market return of the same day and the missing-day flag stay together. Each time a training window is presented, it receives a new uniform random permutation. The model therefore cannot learn a fixed mapping from positions to days.

The three versions share the architecture, the starting weights, the training rows and the order of mini-batches. A separate random generator draws the permutations, so the batch order is identical across versions. The loss comparisons are therefore paired:
- **A against D** measures the predictive value of order of any kind that this model extracts;
- **A against B** measures order within the 21-day blocks;
- **B against D** measures which of the three blocks each return falls in.

The blocks are trading-day blocks counted back from $t$, so they do not coincide with calendar months.

All statements are about predictive information, not causes.

**What the contrast does and does not measure.** Restricting the input (D) can also change how well the network *estimates* order-free features. An LSTM that reads days in sequence summarises the whole window differently from one that reads a random sequence. A difference between A and D therefore combines the information in order with a model-specific estimation effect. We reduce the estimation effect by giving every version the same order-free summaries (section 3.3). We check its size in simulation (section 3.8), but we do not treat the simulated size as transferable: it depends on the simulated process and on the training setup. The empirical contrasts are read as the value of order *as extracted by this architecture and protocol*. They are not used as a model-free lower or upper bound.

### 3.2 Permutation-invariant comparison: DeepSets

As an architecture that cannot use order by construction, we use DeepSets (Zaheer et al., 2017). The same small network $\phi$ is applied to each valid day's (stock return, market return) pair. The day features are pooled by their mean and their maximum over valid days, and the pooled vector goes to the same head as the LSTM:

$$h_{i,t} = \Big[\tfrac{1}{|V_{i,t}|}\textstyle\sum_{s \in V_{i,t}} \phi(u_{i,s}),\ \max_{s\in V_{i,t}} \phi(u_{i,s})\Big],$$

where $V_{i,t}$ is the set of valid days and $\phi$ has two ReLU layers of width $w$. We choose $w$ so that DeepSets has as many parameters as the LSTM of the same size tier (within 1%; table 2).

A 21-day DeepSets model (S21) reads only the last 21 days. It is used for the distribution target only, to separate "the most recent month as a set" from "the whole window as a set". Everything S21 reads is computed from those 21 days:
- the window;
- the volatility used to scale returns and forecasts;
- every static input.

Only the loss divisor uses all 63 days, so that S21 is scored with the same weights as the other models (section 3.5). A unit test changes the 42 older days of every window and checks that S21's inputs, scales and forecasts are unchanged.

### 3.3 Inputs

**Scaling.** Let $\hat\sigma_{i,t}$ be the sample standard deviation of the valid returns in the window, and $\tilde\sigma_{i,t} = \max(\hat\sigma_{i,t}, f)$. The floor $f$ is the 1st percentile of $\hat\sigma$ in the training sample. It prevents stale-price windows from receiving very large weights: in the bottom percentile, 63% of days have a zero return, against 21% on average.

**Per-day inputs.** Each day enters as

$$u_{i,s} = \big(r_{i,s}/\tilde\sigma_{i,t},\ m_s/s_m,\ v_{i,s}\big),$$

where $m_s$ is the Fama–French market return (Mkt−RF plus the risk-free rate, a value-weighted portfolio of CRSP stocks), $s_m$ its root mean square in the training sample, and $v_{i,s}$ equals 1 if the stock has a return on day $s$.

**Missing days.** At most 3 of the 63 days can be missing (see section 4). They affect 1.2% of training windows and 0.2% of validation windows. A missing day enters the LSTM as $(0,0,0)$, and DeepSets excludes it from pooling. Both models also receive the number of missing days as a static input. A fully shuffled LSTM and DeepSets therefore have the same information about the window: the valid day-pairs and the number of missing days. The chronological LSTM additionally knows *where* the missing days are, and version B knows in which 21-day block. We treat this as part of the order information, like the position of any other day.

**Static inputs.** All networks receive the same 15 static inputs, all order-free:
- the stock's size percentile at $t$ (centred), ranked among the stocks whose window qualifies, before any filter on next month;
- standardised $\log\tilde\sigma_{i,t}$;
- the standardised share of zero-return days;
- the number of missing days;
- the 11 empirical quantiles of $r_{i,s}/\tilde\sigma_{i,t}$ over valid days, at the levels $\mathcal{T}$.

The quantiles give every version the same starting summary of the window's distribution. This reduces the estimation effect described in section 3.1. Price is not used. Every scaling constant is estimated on training rows only.

### 3.4 Architectures and outputs

**LSTM.** One layer with hidden size $H \in \{32, 64\}$; the summary is the hidden state after the last day.
- Initialisation: Xavier for the input weights, orthogonal for the recurrent weights.
- The forget-gate bias starts at 1.

**Head.** Common to all networks:
- input: the summary and the static inputs;
- one hidden layer of 32 ReLU units;
- output: 11 numbers (distribution) or 1 (mean).

**Quantile outputs and non-crossing.** For the distribution, the 11 raw outputs $a_1,\dots,a_{11}$ are mapped to ordered quantiles in standardised units: $q_{0.50} = a_6$, and each quantile above (below) the median adds (subtracts) $\operatorname{softplus}(a_k) > 0$ to its inner neighbour. The forecast in returns is $\hat q_{\tau,i,t} = \tilde\sigma_{i,t}\, q_\tau$. The output biases start at the unconditional training quantiles of $r/\tilde\sigma$, and the output weights are scaled by 0.1, so an untrained network forecasts the unconditional distribution.

**Mean output.** The forecast is $\hat y_{i,t+1} = c \cdot a$, where $c$ is one constant for all stock-months: the standard deviation of $y$ in the training sample ($c = 0.094$). We do not multiply by each stock's volatility: the network learns from its inputs how large each forecast should be.

**Static MLP (diagnostic).** The same head with no window summary, fed only the 15 static inputs (875 parameters for the distribution, 545 for the mean). If the LSTM and DeepSets do not beat it, the day-level window adds nothing beyond the order-free summaries. It also counts as a benchmark in primary test 3.

### 3.5 Losses

**Distribution.** For quantile level $\tau$, the pinball loss is $\rho_\tau(e) = \max(\tau e, (\tau-1)e)$. Each forecast is scored against every valid trading day $d$ of month $t+1$:

$$\ell^{\text{dist}}_{i,t} = \sum_{\tau\in\mathcal{T}} w_\tau\ \frac{1}{N_{i,t+1}}\sum_{d=1}^{N_{i,t+1}} \frac{\rho_\tau\big(r_{i,d} - \hat q_{\tau,i,t}\big)}{\tilde\sigma^{(63)}_{i,t}},$$

with equal weights $w_\tau = 1/11$. The divisor $\tilde\sigma^{(63)}_{i,t}$ is the floored 63-day volatility. It is applied exactly once and is the same for every model, S21 included. It makes the score comparable across stocks of different volatility, and it is a weight in the score, never an input.

We also report:
- the same loss with trapezoid weights that approximate an integral over $\tau \in [0.01, 0.99]$;
- the loss by group of levels: lower tail 1–5%, centre 10–90%, upper tail 95–99%;
- the raw pinball loss without the divisor, in return units.

**Mean.** The loss is the squared error $\ell^{\text{mean}}_{i,t} = (y_{i,t+1} - \hat y_{i,t+1})^2$ on the raw relative return, without winsorisation. Training and evaluation use the same loss.

### 3.6 Benchmarks

**Distribution.**
- *Historical simulation*: the empirical quantiles of the last 63 days, and separately of the last 21 days.
- *Filtered historical simulation*: standardised residuals rescaled by an EWMA volatility with $\lambda = 0.94$.
- *HAR quantile model*: a log-HAR regression of next month's realised variance on 1-, 5-, 21- and 63-day realised variances, combined with a pooled standardised quantile shape.
- *Linear quantile regressions*: the flattened window (each day's returns, flag and absolute return) and the static inputs, mapped linearly to the 11 raw outputs, with the same non-crossing transformation. The days are given either chronologically or sorted by return, with ties in the stock return broken by the market return. The sorted version is therefore an exact function of the set of days: an order-free linear benchmark.
- *The static MLP.*

**Mean.**
- the zero forecast;
- one-month reversal;
- MAX (largest daily return of the last month);
- CRO (Mohrschladt, 2021: correlation of the last month's daily returns with days to month-end);
- idiosyncratic volatility (residual s.d. from a 21-day FF3 regression);
- the static MLP.

Each signal is turned into a return forecast by a pooled linear regression on every training stock-month. We also use a ridge regression on the flattened window and statics, chronological and sorted, fitted on the training sample of the networks.

Penalties are chosen on the validation years. All benchmarks are trained on the same targets as the networks.

### 3.7 Evaluation and inference

**Monthly paired differences.** Stocks in the same month share news, so stock-level errors are not independent. For two forecasters, we average each one's loss within month $t$ and take the difference

$$\Delta_t = \bar\ell^{\,\text{restricted}}_t - \bar\ell^{\,\text{richer}}_t.$$

The reported gain is $\bar\Delta / \bar\ell^{\,\text{restricted}}$, in percent.

**Uncertainty.**
- Newey–West standard errors with 6 lags (3 and 12 as robustness).
- 95% intervals from a moving-block bootstrap of 12-month blocks (2,000 draws).

**Primary tests.** Six tests, with two-sided p-values and Holm's correction across all six. For each target:
1. A against D;
2. A against B;
3. the best network against the best benchmark, both selected on the validation years, the static MLP counting as a benchmark: A against the static MLP (distribution) and A against the chronological ridge (mean). The comparison of A with the sorted linear quantile regression, the best benchmark that does not share our inputs, is reported outside the Holm family.

**Mean target, further measures.**
- Out-of-sample $R^2$ against the zero forecast, $1 - \sum_t \overline{(y-\hat y)^2}_t / \sum_t \overline{y^2}_t$.
- **Rank information coefficient (secondary).** The squared error asks how close a forecast is to the realised return. The rank IC asks whether the forecast puts the stocks in the right order. A forecast can rank well and still have a poor squared error, for example if its spread across stocks is much too small. For month $t$,

  $$IC_t = \operatorname{corr}\big(\operatorname{rank}(\hat y_{\cdot,t+1}),\ \operatorname{rank}(y_{\cdot,t+1})\big),$$

  the Spearman correlation across all stocks of the month. Tied values get average ranks. A month with a constant forecast has an undefined IC, so the zero forecast has none.
  - Reported for every mean model and benchmark: the equal-weighted mean of $IC_t$ over months, its standard deviation, the monthly ICIR (mean / standard deviation), the share of positive months, a Newey–West $t$ (6 lags) and a 12-month block-bootstrap 95% interval.
  - **Paired IC differences.** A positive IC for A and a positive IC for D do not show that A ranks better than D. We therefore test the monthly difference $\Delta IC_t = IC_{\text{richer},t} - IC_{\text{restricted},t}$ with the same inference, for five pairs:
    - A − D: order of any kind;
    - A − B: order within the 21-day blocks;
    - B − D: which block each day is in;
    - A − chronological ridge: a non-linear sequence model over a linear one;
    - DeepSets − static MLP: the set of daily returns over the static summaries.
  - The IC is computed on the deployed forecasts: averaged over the two seeds and, for B and D, over the 16 permutations. Every model is scored on the same stock-months.
  - The rank IC is a secondary measure, fixed before the test read. Training, tuning and the six primary tests use the squared error only. The IC results are reported with unadjusted intervals and are not part of the Holm family.
- Decile portfolios sorted on the forecast, equal- and value-weighted (market value at the forecast date), with long–short alphas against FF5 plus momentum (Newey–West, 6 lags), turnover, and returns net of 10 bp one-way costs.
- The same portfolios bought at the close of the first trading day of the target month (skip a day), against the bid-ask bounce: each stock's first return of the month is dropped, delisting returns are kept, and the factors leave out the first day too.

**Distribution target, further measures.** Value-at-Risk at 1%, 2.5% and 5%, from the quantile forecasts:
- hit rates, as the average of the monthly hit rates, with month-block bootstrap intervals for that same average;
- coverage by tercile of predicted risk and by day-of-month group;
- interval width.

These are descriptive and are not formal tests.

**Added after the test read (descriptive).** The gains of every primary and secondary pair by five-year block, with the share of months in which the richer model has the lower loss, and the distribution gains without March 2020 and without the five months with the largest gains. They were not planned before the read and do not change the main results, which keep every month.

### 3.8 Simulation check

Before using real data, the whole pipeline is run on simulated panels with the same shape (500 stocks, 150 months, 63-day windows). The simulated daily return is $\beta_i m_s + \varepsilon_{i,s}$, with $m_s \sim N(0, 0.01^2)$ i.i.d. Four processes for $\varepsilon$:

| World | Process | Expected result |
|---|---|---|
| iid | Student-$t_5$, independent over days | A and D tie (both targets) |
| GARCH | GARCH(1,1), $\alpha = 0.08$, $\beta = 0.90$, $t_6$ shocks | A beats D on the distribution; tie on the mean |
| Reversal | next month's drift = $-0.5\times$ the last five days' return | A beats D on the mean |
| Oldest month | next month's volatility depends on the oldest month of the window | A and B beat D on the distribution |

A unit test confirms that the iid world contains no order (no autocorrelation in levels or squares, and the same average move at every position).

All three positive checks pass clearly:
- GARCH distribution: +0.36%, $t = 8.5$;
- reversal mean: +5.1%, $t = 16$;
- oldest-month distribution, A against D: +3.1%, $t = 46$.

In the iid world, the mean contrast is zero. The distribution contrast is slightly negative ($-0.13\%$, $t = -2.8$): the estimation effect of section 3.1. Before the window quantiles were added as statics, it was $-0.26\%$. We report this as evidence that the comparison is not free of estimation effects. We do not use it to adjust, bound or reinterpret the empirical contrasts, because its size depends on the simulated process and the training setup.

---

## 4. Data

- **Source.** CRSP daily stock file, 1970–2025, from two downloads (1970–2000 and 1995–2025) that are identical on the years they share; the second is used from 2001. The market return is the Fama–French market return (Mkt−RF plus the risk-free rate). Factors (FF5 and momentum) come from the Ken French data library.
- **Universe at each month-end.** US ordinary common shares on NYSE, AMEX or NASDAQ, trading normally, with price of at least \$5 and market value at least the NYSE 20th percentile. All conditions use information available at $t$.
- **Stock-months.** A stock-month is kept if the window has at least 60 valid returns out of 63 and non-zero volatility, and if next month has at least one return.
  - Delisting returns are included when CRSP has them.
  - Stock-months that delist next month without a delisting return are dropped: 36 cases (22 before 2001), with no imputation.
  - Of 1,289,681 eligible stock-months with forecast dates from January 1973 to November 2025, 1,273,877 are kept. The median month has 1,928 stocks.
- **Splits, by the year of the target month.**
  - *Training:* 1973–1990, 378,042 stock-months. The networks use a sample of 149,855 stock-months, the same number from each of 215 months, so that every month counts equally, as in the evaluation.
  - *Validation:* 1991–1995, all 132,787 stock-months over 60 months.
  - *Test:* 1996–2025, 763,048 stock-months over 360 months, run once from the frozen settings and read once (23 December 2026).

---

## 5. Implementation

**Training.**
- Optimiser: AdamW ($\beta = (0.9, 0.999)$), weight decay $10^{-4}$ on weight matrices only.
- Mini-batches of 1,024; gradient norm clipped at 1. We record the norm before clipping and the share of clipped steps.
- At most 20 epochs. Training stops after 3 epochs without any improvement in validation loss, and the weights of the best epoch are kept.
- The validation windows of B and D are shuffled once with a fixed seed. Every epoch and every candidate is judged on the same shuffled windows.
- At prediction, B and D forecasts are averaged over $K = 16$ permutations.

**Tuning (one seed).** 4 models (A, B, D, DeepSets) × 2 targets × 2 sizes ($H \in \{32, 64\}$) × 2 learning rates ($3\times10^{-4}$, $10^{-3}$) = 32 fits. The rule for choosing was fixed before tuning:
1. A, B and D share one size and one learning rate, chosen by their average validation loss, so that only the order differs.
2. The smaller size is kept unless the larger one is more than 0.5% better.
3. DeepSets takes the same size tier and its own best learning rate.
4. Each version keeps its own best number of epochs at the chosen setting. All versions had the same budget and stopping rule, but they need not learn at the same speed. These numbers are frozen for the test refits.

**Chosen settings.**

| Target | Size | Learning rate, LSTM / DeepSets | Epochs, A / B / D / DeepSets |
|---|---|---|---|
| Distribution | 32 | $3\times10^{-4}$ / $3\times10^{-4}$ | 15 / 8 / 12 / 8 |
| Mean | 32 | $10^{-3}$ / $10^{-3}$ | 5 / 3 / 4 / 3 |

For both targets the larger size was not worth it:
- distribution: its best average validation loss was 0.06% *higher*;
- mean: it was 0.01% lower, far below the 0.5% threshold.

No fit reached the 20-epoch limit, and no gradient step was clipped in any fit.

S21 is not part of the tuning grid. It takes the size and learning rate of DeepSets for the distribution; its number of epochs, chosen by the same rule on the validation years, is 7.

**Mean target check.** Before tuning, we checked that the raw, unwinsorised target with one common output scale does not cause optimisation problems. We trained the chronological LSTM (size 32) at both learning rates in two setups:
- the main setup;
- a target winsorised at 1%/99% each month, with the volatility as output scale.

In all four runs:
- the training loss fell smoothly;
- no gradient step was clipped;
- the best validation $R^2$ was similar: 0.46% for the main setup against 0.49% for the winsorised one, a difference of the order of the epoch-to-epoch noise.

We kept the main setup.

The learning-rate grid excludes $3\times10^{-3}$: in the simulation check, it made the chronological LSTM unstable after the first epoch, which would bias the comparison against A.

**Test refits.** Walk-forward over 1996–2025 in six five-year blocks (1996–2000, …, 2021–2025). Before each block, every model is refitted from scratch on an expanding window: all stock-months whose target month is between January 1973 and the December before the block. The last training label is therefore known at the block's first forecast date. The validation years enter the first block's training window; nothing is chosen with them any more.
- The networks use a month-balanced training sample of 150,000 stock-months (one sample per block, seed 1729), the frozen sizes and learning rates, and the frozen numbers of epochs, without early stopping. Every scaling constant and the head's starting quantiles are re-estimated on the block's training sample.
- Each network is fitted with two seeds (1729 and 2026), which change the starting weights, the batch order and the permutations; the two forecasts are averaged. B and D are also averaged over 16 permutations at prediction.
- The benchmarks are refitted on the same window with their frozen penalties: HAR and the signal regressions on every training stock-month, the linear quantile regressions (2 epochs) and the ridges on the training sample.
- Every model forecasts exactly the same stock-months, 763,048 in total; the forecasts are checked on their identifiers before scoring.

**Parameter counts (15 static inputs).**

| Tier | LSTM, distribution | DeepSets, distribution (width) | LSTM, mean | DeepSets, mean |
|---|---|---|---|---|
| 32 | 6,635 | 6,608 (49) | 6,305 | 6,278 |
| 64 | 20,587 | 20,455 (110) | 20,257 | 20,125 |

**Computation.** Everything runs on a laptop CPU (12 cores), PyTorch 2.15. Permutations are drawn with NumPy, 20 times faster than with PyTorch on this machine. The 32 tuning fits took 3.2 hours in total (1 to 19 minutes each). The four static-MLP fits took under a minute together, and the benchmarks about 15 minutes. The 132 network fits of the test took 3.7 hours, about 4 hours with the benchmarks.

**Reproducibility.**
- Every fit is written to a ledger with its settings, learning curve and checkpoint.
- All random numbers come from fixed seeds.
- Unit tests cover the permutations, the invariance of DeepSets, the losses, the S21 isolation, the missing-day handling, the fixed validation shuffles, the selection rule, the rank IC (ties, constant forecasts, paired differences), the timing of the walk-forward labels and windows, the run fingerprints, the VaR and portfolio calculations, and the alignment of the saved forecasts.
- The aggregate tables of the test are in `results/`, so the paper's tables and figures can be rebuilt without CRSP (notebooks 06 to 08).
