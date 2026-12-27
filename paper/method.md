# Set or Sequence? — Method, data and implementation (notes)

*Technical notes on sections 3 to 5 of the paper, with the settings, initialisation, seeds and checks that didn't fit in the paper. Sections 3.1 to 3.8, 4 and 5 are the method as it was frozen before the test (git tag `test-freeze`). Section 3.9 is what I added after reading the test. Drafted with the help of Claude Code.*

---

## 3. Method

### 3.1 Question and design

For a stock $i$ at the end of month $t$, $x_{i,t} = (r_{i,t-L+1},\dots,r_{i,t})$ are its last $L = 63$ daily returns. Volatility, skewness, short-term reversal or MAX only depend on the *set* of these returns, or on a few fixed positions in it. The question is whether the *order* of the returns tells something about next month that the set doesn't, for two targets:

1. **Distribution.** Eleven quantiles of next month's daily returns, $\tau \in \mathcal{T} = \{0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975, 0.99\}$.
2. **Mean.** Next month's compounded return minus the average return of all the stocks that month, $y_{i,t+1} = R_{i,t+1} - \frac{1}{n_{t+1}}\sum_j R_{j,t+1}$.

The model stays the same, only what it can see of the order changes. The same LSTM is trained on three versions of each window:

| Version | What is done to the window | What it still knows |
|---|---|---|
| A, chronological | nothing | the full sequence |
| B, shuffled inside 21-day blocks | days shuffled inside each block of 21 trading days, blocks counted back from $t$ | the days of each block, and which block is which |
| D, fully shuffled | all 63 days shuffled | only the set of days |

A shuffle always moves a whole day: the stock return, the market return and the missing-day flag stay together. Each time a training window is used, it gets a new random shuffle, so the model can't learn a fixed link between positions and days.

The three versions have the same architecture, starting weights, training rows and batch order. The shuffles come from a separate random generator, so the batch order is the same for all of them. So the comparisons are paired:
- **A against D**: the order of any kind, as this model uses it;
- **A against B**: the order inside the 21-day blocks;
- **B against D**: in which of the three blocks each day is.

The blocks are counted back from $t$ in trading days, so they are not calendar months. Everything is about predictive information, not causes.

**What A against D measures.** Shuffling the input can also change how well the network *learns* the features that don't depend on the order. An LSTM that reads the days in order summarises the window differently from one that reads them shuffled. So a difference between A and D mixes the information in the order with an estimation effect that depends on the model. To reduce it, every version gets the same order-free summaries (section 3.3). I check its size in the simulation (section 3.8), but that size depends on the simulated process and the training setup, so I don't carry it over to the real data. The results are the value of the order for this architecture and this protocol, not a bound that would hold for any model.

### 3.2 A model that can't see the order: DeepSets

DeepSets (Zaheer et al., 2017) can't use the order at all. The same small network $\phi$ is applied to each valid day's pair (stock return, market return), the results are pooled with the mean and the max over the valid days, and this goes into the same head as the LSTM:

$$h_{i,t} = \Big[\tfrac{1}{|V_{i,t}|}\textstyle\sum_{s \in V_{i,t}} \phi(u_{i,s}),\ \max_{s\in V_{i,t}} \phi(u_{i,s})\Big],$$

where $V_{i,t}$ is the set of valid days and $\phi$ has two ReLU layers of width $w$. I pick $w$ so that DeepSets has the same number of parameters as the LSTM of the same size, within 1% (counts in section 5).

S21 is a DeepSets that only reads the last 21 days, for the distribution only. It separates "the last month as a set" from "the whole window as a set". Everything it uses comes from these 21 days:
- the window;
- the volatility used to scale the returns and the forecasts;
- all the static inputs.

Only the loss divisor uses the 63 days, so S21 is scored with the same weights as the other models (section 3.5). A unit test changes the 42 older days of every window and checks that S21's inputs, scales and forecasts don't move.

### 3.3 Inputs

**Scaling.** $\hat\sigma_{i,t}$ is the standard deviation of the valid returns of the window, and $\tilde\sigma_{i,t} = \max(\hat\sigma_{i,t}, f)$. The floor $f$ is the 1st percentile of $\hat\sigma$ in the training sample. Without it, windows with stale prices would get huge weights: in the bottom percentile, 63% of the days have a zero return, against 21% on average.

**Daily inputs.** Each day enters as

$$u_{i,s} = \big(r_{i,s}/\tilde\sigma_{i,t},\ m_s/s_m,\ v_{i,s}\big),$$

where $m_s$ is the Fama–French market return (Mkt−RF plus the risk-free rate, a value-weighted portfolio of CRSP stocks), $s_m$ its root mean square in the training sample, and $v_{i,s} = 1$ if the stock has a return on day $s$.

**Missing days.** A window can have at most 3 missing days out of 63 (section 4). That is 1.2% of the training windows and 0.2% of the validation windows. A missing day enters the LSTM as $(0,0,0)$, and DeepSets leaves it out of the pooling. Both also get the number of missing days as a static input. So a fully shuffled LSTM and DeepSets know the same about the window: the valid days and how many are missing. The chronological LSTM also knows *where* the missing days are, and B knows in which block. I count this as part of the order, like the position of any other day.

**Static inputs.** All the 63-day models (the three LSTM versions, DeepSets, the static MLP, the linear quantile regressions and the ridges) get the same 15 static inputs, and none of them depends on the order. S21 gets the same list, computed on its 21 days (section 3.2):
- the size percentile at $t$ (centred), ranked among the stocks whose window qualifies, before any filter on next month;
- $\log\tilde\sigma_{i,t}$, standardised;
- the share of days with a zero return, standardised;
- the number of missing days;
- the 11 empirical quantiles of $r_{i,s}/\tilde\sigma_{i,t}$ over the valid days, at the levels $\mathcal{T}$.

With the quantiles, every version starts from the same summary of the window's distribution, which reduces the estimation effect of section 3.1. The price is not used. All the scaling constants are estimated on training rows only.

### 3.4 Networks and outputs

**LSTM.** One layer, hidden size $H \in \{32, 64\}$, and the summary is the hidden state after the last day.
- Xavier initialisation for the input weights, orthogonal for the recurrent weights.
- The forget-gate bias starts at 1.

**Head**, the same for all the networks:
- input: the summary and the static inputs;
- one hidden layer of 32 ReLU units;
- output: 11 numbers (distribution) or 1 (mean).

**Quantile outputs.** The 11 raw outputs $a_1,\dots,a_{11}$ become ordered quantiles in standardised units: $q_{0.50} = a_6$, and each quantile above (below) the median adds (removes) $\operatorname{softplus}(a_k) > 0$ to its neighbour closer to the median, so the quantiles never cross. The forecast in returns is $\hat q_{\tau,i,t} = \tilde\sigma_{i,t}\, q_\tau$. The output biases start at the training quantiles of $r/\tilde\sigma$ and the output weights are multiplied by 0.1, so before training the network forecasts the unconditional distribution.

**Mean output.** $\hat y_{i,t+1} = c \cdot a$, with one constant $c$ for all the stock-months: the standard deviation of $y$ in the training sample ($c = 0.094$). I don't multiply by each stock's volatility, the network learns from its inputs how big each forecast should be.

**Static MLP.** The same head without the window, with only the 15 static inputs (875 parameters for the distribution, 545 for the mean). If the LSTM and DeepSets don't beat it, the daily returns add nothing on top of the summaries. It also counts as a benchmark in primary test 3.

### 3.5 Losses

**Distribution.** The pinball loss at level $\tau$ is $\rho_\tau(e) = \max(\tau e, (\tau-1)e)$. Each forecast is scored against every valid day $d$ of month $t+1$:

$$\ell^{\text{dist}}_{i,t} = \sum_{\tau\in\mathcal{T}} w_\tau\ \frac{1}{N_{i,t+1}}\sum_{d=1}^{N_{i,t+1}} \frac{\rho_\tau\big(r_{i,d} - \hat q_{\tau,i,t}\big)}{\tilde\sigma^{(63)}_{i,t}},$$

with equal weights $w_\tau = 1/11$. The divisor $\tilde\sigma^{(63)}_{i,t}$ is the floored 63-day volatility. It is applied once, it's the same for every model (S21 included), and it's only a weight in the score, never an input. It makes stocks with different volatilities comparable.

I also report:
- the same loss with trapezoid weights, which approximate an integral over $\tau$ from 0.01 to 0.99;
- the loss by group of levels: lower tail 1–5%, centre 10–90%, upper tail 95–99%;
- the raw pinball loss without the divisor, in returns.

**Mean.** Squared error on the raw relative return, without winsorisation: $\ell^{\text{mean}}_{i,t} = (y_{i,t+1} - \hat y_{i,t+1})^2$. The same loss is used for training and for the evaluation.

### 3.6 Benchmarks

**Distribution.**
- *Historical simulation*: the empirical quantiles of the last 63 days, and of the last 21 days.
- *Filtered historical simulation*: the returns standardised and rescaled with an EWMA volatility, $\lambda = 0.94$.
- *HAR-style model*: a regression of the log of next month's mean squared daily return on the log of the mean squared return over the last 1, 5, 21 and 63 days, with a pooled standardised quantile shape.
- *Linear quantile regressions*: the flattened window (each day's returns, flag and absolute return) and the statics, mapped linearly to the 11 raw outputs, with the same non-crossing step as the networks. The days are either in chronological order or sorted by return (ties broken by the market return). The sorted one only depends on the set of days, so it's a linear benchmark without the order.
- *The static MLP.*

**Mean.**
- the zero forecast;
- one-month reversal (return of the last 21 trading days);
- MAX (largest daily return of the last 21 trading days);
- CRO (Mohrschladt, 2021: correlation of the last 21 daily returns with the number of days left to month-end);
- idiosyncratic volatility (residual s.d. of a 21-day FF3 regression);
- the static MLP.

Each signal becomes a return forecast through a pooled linear regression on all the training stock-months. There are also two ridge regressions on the flattened window and the statics, chronological and sorted, fitted on the same training sample as the networks.

The penalties are chosen on the validation years. All the benchmarks have the same targets as the networks.

### 3.7 Evaluation and inference

**Monthly differences.** Stocks of the same month share the same news, so their errors are not independent. For two models, I average each one's loss over the stocks of month $t$ and take the difference

$$\Delta_t = \bar\ell^{\,\text{restricted}}_t - \bar\ell^{\,\text{richer}}_t.$$

The gain is $\bar\Delta / \bar\ell^{\,\text{restricted}}$, in percent.

**Uncertainty.**
- Newey–West with 6 lags (3 and 12 as a check).
- 95% intervals from a block bootstrap with 12-month blocks (2,000 draws).

**Primary tests.** Six tests, two-sided, with the Holm correction over the six. For each target:
1. A against D;
2. A against B;
3. the best network against the best benchmark, both picked on the validation years, with the static MLP counted as a benchmark: A against the static MLP (distribution) and A against the chronological ridge (mean).

A against the sorted linear quantile regression (a linear benchmark without the order) is reported too, but outside the Holm correction.

**Mean target, other measures.**
- Out-of-sample $R^2$ against the zero forecast, $1 - \sum_t \overline{(y-\hat y)^2}_t / \sum_t \overline{y^2}_t$.
- **Rank IC (secondary).** The squared error looks at how close a forecast is to the realised return, the rank IC at whether it puts the stocks in the right order. For month $t$,

  $$IC_t = \operatorname{corr}\big(\operatorname{rank}(\hat y_{\cdot,t+1}),\ \operatorname{rank}(y_{\cdot,t+1})\big),$$

  the Spearman correlation over all the stocks of the month. Ties get average ranks. A constant forecast has no IC, so the zero forecast has none.
  - For every mean model and benchmark: the average IC over the months, its standard deviation, the ICIR (mean / sd), the share of positive months, a Newey–West $t$ (6 lags) and a 12-month block-bootstrap 95% interval.
  - **Paired IC differences.** A and D can both have a positive IC without A ranking better than D, so I test the monthly difference $\Delta IC_t = IC_{\text{richer},t} - IC_{\text{restricted},t}$ the same way, for five pairs:
    - A − D: order of any kind;
    - A − B: order inside the 21-day blocks;
    - B − D: which block each day is in;
    - A − chronological ridge: a non-linear sequence model against a linear one;
    - DeepSets − static MLP: the daily returns as a set against the static summaries.
  - The IC uses the forecasts that are actually scored: averaged over the two seeds and, for B and D, over the 16 shuffles. All the models are scored on the same stock-months.
  - The rank IC was fixed before the test read, but it's secondary: training, tuning and the six primary tests only use the squared error. Its intervals are not adjusted and it's not in the Holm correction.
- Decile portfolios sorted on the forecast, equal- and value-weighted (market value at the forecast date): the long-short return, its alpha against FF5 and momentum (Newey–West, 6 lags), the turnover, and the return after 10 bp per dollar traded. The turnover doesn't count how the weights drift during the month, so the net number is only a rough guide.
- The same portfolios bought at the close of the first trading day of the month (skip a day). This was planned at the freeze, but the exact rules were fixed after the read (section 3.9).

**Distribution target, other measures.** VaR at 1%, 2.5% and 5%, from the quantile forecasts:
- hit rates, as the average of the monthly hit rates, with block-bootstrap intervals over the months;
- hit rates by tercile of predicted risk and by group of days of the month, pooling the stock-days of each group;
- the width of the interval.

None of these are formal tests.

### 3.8 Simulation check

Before using real data, I ran a simplified version of the pipeline on simulated panels with the same window shape (63-day windows, next month as the target). Each world is one panel of 500 stocks and 150 months of exactly 21 days: 100 months to train, 20 to validate (early stopping) and 30 to test, with one seed and Newey–West with 3 lags. The simulated daily return is $\beta_i m_s + \varepsilon_{i,s}$, with $m_s \sim N(0, 0.01^2)$ iid, and four processes for $\varepsilon$:

| World | Process | What should come out |
|---|---|---|
| iid | Student-$t_5$, independent over days | A and D tie (both targets) |
| GARCH | GARCH(1,1), $\alpha = 0.08$, $\beta = 0.90$, $t_6$ shocks | A beats D on the distribution, tie on the mean |
| Reversal | next month's drift = $-0.5\times$ the last five days' return | A beats D on the mean |
| Oldest month | next month's volatility depends on the oldest month of the window | A and B beat D on the distribution |

A unit test checks that the iid world has no order (no autocorrelation in levels or squares, and the same average move at every position).

The three positive checks pass clearly:
- GARCH, distribution: +0.36%, $t = 8.5$;
- reversal, mean: +5.1%, $t = 16$;
- oldest month, distribution, A against D: +3.1%, $t = 46$.

In the iid world, the mean contrast is zero. The distribution contrast is slightly negative ($-0.13\%$, $t = -2.8$), which is consistent with the estimation effect of section 3.1. Before the window quantiles were added to the statics, it was $-0.26\%$. In the oldest-month world, A is also 0.15% worse than B ($t = -7.8$), so the same effect can work against A in A against B. With one panel and one seed per world, this shows that the effect can exist, not how big it is in general, so I don't use it to correct the real results.

### 3.9 After the test read (not planned)

Everything above was fixed before I read the test. I added the following afterwards. It changes no model, setting or test, and the six primary tests still use all 360 months:
- the gains of every primary and secondary pair by five-year block, with the share of months won by the richer model;
- the distribution gains and their $t$-statistics without the five months with the biggest A–D gains (March 2020, October 2008, August 2011, August 1998, August 2007), taken out of every comparison. I picked these months by the size of the gains, after the read;
- the paired comparison of the A and D decile spreads, at the month-end close and one day later, and how much spread each model loses when bought a day later;
- the exact rules of the skip-a-day portfolios: each stock's first valid return of the month is dropped, delisting returns are kept, a stock with no return left (for example one that delisted on the first day) is left out that month, the value weights keep the month-end market values, and the factors also leave out the first trading day.

---

## 4. Data

- **Source.** CRSP daily stock file, 1970–2025, from two downloads (1970–2000 and 1995–2025) that are identical on the years they share; I use the second one from 2001. The market return is the Fama–French one (Mkt−RF plus the risk-free rate). The factors (FF5 and momentum) come from the Ken French data library.
- **Universe at each month-end.** US ordinary common shares on NYSE, AMEX or NASDAQ, trading normally, with a price of at least \$5 and a market value of at least the NYSE 20th percentile. All of it is known at $t$.
- **Stock-months.** A stock-month is kept if the window has at least 60 valid returns out of 63, a volatility above zero, and if next month has at least one return.
  - Delisting returns are included when CRSP has them.
  - The 36 stock-months that delist next month without a delisting return are dropped (22 of them before 2001), without imputing anything.
  - Out of 1,289,681 eligible stock-months, with forecast dates from January 1973 to November 2025, 1,273,877 are kept. The median month has 1,928 stocks.
- **Splits, by the year of the target month.**
  - *Training:* 1973–1990, 378,042 stock-months. The networks use a sample of 149,855 of them, the same number from each of the 215 months, so every month counts the same, like in the evaluation.
  - *Validation:* 1991–1995, all 132,787 stock-months over 60 months.
  - *Test:* 1996–2025, 763,048 stock-months over 360 months, run once with the frozen settings and read once (23 December 2026).

---

## 5. Implementation

**Training.**
- AdamW ($\beta = (0.9, 0.999)$), weight decay $10^{-4}$ on the weight matrices only.
- Mini-batches of 1,024, gradient norm clipped at 1. The norm before clipping and the share of clipped steps are logged.
- At most 20 epochs. Training stops after 3 epochs without improvement of the validation loss, and the weights of the best epoch are kept.
- The validation windows of B and D are shuffled once with a fixed seed, so every epoch and every setting is judged on the same shuffled windows.
- When forecasting, B and D are averaged over $K = 16$ shuffles.

**Tuning (one seed).** 4 models (A, B, D, DeepSets) × 2 targets × 2 sizes ($H \in \{32, 64\}$) × 2 learning rates ($3\times10^{-4}$, $10^{-3}$) = 32 fits. The rule to choose was fixed before the tuning:
1. A, B and D share one size and one learning rate, picked on their average validation loss, so only the order differs between them.
2. The smaller size is kept unless the bigger one is more than 0.5% better.
3. DeepSets gets the same size tier and its own best learning rate.
4. Each version keeps its own best number of epochs at the chosen setting. They all had the same budget and stopping rule, but they don't have to learn at the same speed. These numbers are frozen for the test refits.

**Chosen settings.**

| Target | Size | Learning rate, LSTM / DeepSets | Epochs, A / B / D / DeepSets |
|---|---|---|---|
| Distribution | 32 | $3\times10^{-4}$ / $3\times10^{-4}$ | 15 / 8 / 12 / 8 |
| Mean | 32 | $10^{-3}$ / $10^{-3}$ | 5 / 3 / 4 / 3 |

The bigger size was not worth it for either target:
- distribution: its best average validation loss was 0.06% *higher*;
- mean: 0.01% lower, far below the 0.5% threshold.

No fit hit the 20-epoch limit, and no gradient step was ever clipped.

With one seed, A beat D on the distribution only at the chosen setting; D was slightly better at the three others. The setting is chosen on the average of A, B and D, and B and D alone would have picked the same one. The tuning ran on an earlier build of the panel (data up to 2000). Two small fixes were made before the test (stocks sorted by PERMNO, and the size percentile ranked before the next-month filters), see the decision log.

S21 is not in the tuning grid. It takes the size and learning rate of DeepSets for the distribution, and its number of epochs, picked with the same rule on the validation years, is 7.

**Mean target check.** Before tuning, I checked that the raw target (not winsorised) with one common output scale doesn't cause problems in training. I trained the chronological LSTM (size 32) at both learning rates in two setups:
- the main one;
- a target winsorised at 1%/99% each month, with the volatility as output scale.

In all four runs:
- the training loss fell smoothly;
- no gradient step was clipped;
- the best validation $R^2$ was about the same: 0.46% for the main setup against 0.49% winsorised, which is within the noise from one epoch to the next.

So I kept the main setup.

The learning-rate grid leaves out $3\times10^{-3}$: in the simulation check it made the chronological LSTM unstable after the first epoch, which would have biased the comparison against A.

**Test refits.** Walk-forward over 1996–2025 in six blocks of five years (1996–2000, …, 2021–2025). Before each block, every model is refitted from scratch on all the stock-months whose target month is between January 1973 and the December before the block. So the last training label is known at the block's first forecast date. The validation years are now part of the first block's training data, and nothing is chosen with them anymore.
- The networks use a month-balanced sample of 150,000 stock-months (one per block, seed 1729), the frozen sizes and learning rates, and the frozen numbers of epochs, without early stopping. All the scaling constants and the head's starting quantiles are estimated again on each block's sample.
- Each network is fitted with two seeds (1729 and 2026), which change the starting weights, the batch order and the shuffles, and the two forecasts are averaged. B and D are also averaged over 16 shuffles.
- The benchmarks are refitted on the same data with their frozen penalties: HAR and the signal regressions on all the training stock-months, the linear quantile regressions (2 epochs) and the ridges on the training sample.
- All the models forecast exactly the same 763,048 stock-months, and this is checked on the identifiers before the scoring.

**Parameter counts (15 static inputs).**

| Size | LSTM, distribution | DeepSets, distribution (width) | LSTM, mean | DeepSets, mean |
|---|---|---|---|---|
| 32 | 6,635 | 6,608 (49) | 6,305 | 6,278 |
| 64 | 20,587 | 20,455 (110) | 20,257 | 20,125 |

**Computation.** Everything ran on my laptop's CPU (12 cores), with PyTorch 2.15. The shuffles are drawn with NumPy, 20 times faster than with PyTorch on this machine. The 32 tuning fits took 3.2 hours in total (1 to 19 minutes each), the four static-MLP fits under a minute, and the benchmarks about 15 minutes. The 132 network fits of the test took 3.7 hours, about 4 hours with the benchmarks.

**Reproducibility.**
- Every fit is saved in a ledger with its settings, learning curve and checkpoint.
- All the random numbers come from fixed seeds.
- The unit tests cover the shuffles, the invariance of DeepSets, the losses, S21 only reading its 21 days, the missing days, the fixed validation shuffles, the selection rule, the rank IC (ties, constant forecasts, paired differences), the timing of the walk-forward labels and windows, the run fingerprints, the VaR and portfolio calculations, and the alignment of the saved forecasts.
- The aggregate tables of the test are in `results/`, so the paper's tables and figures can be rebuilt without CRSP (notebooks 06 to 08).
