# Weather → Natural Gas

**Does unusually cold weather predict Henry Hub natural gas futures?**
A personal quant research project: a heating-degree-day signal, a leak-free backtest, the look-ahead bug that made an earlier version look profitable, and an honest answer.

[![tests](https://github.com/kalnajja/gas-trading/actions/workflows/tests.yml/badge.svg)](https://github.com/kalnajja/gas-trading/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

---

## TL;DR

- **Idea.** When a day is much colder than the recent norm, heating demand for gas jumps. Go long natural gas futures after unusually cold days (optionally short after unusually warm ones), sized to a 10% volatility target.
- **What went wrong first.** An earlier version reported a training Sharpe of **0.91**. That number came from a look-ahead bug: `ret1.shift(lag)` paid each position a return that had happened *before* its signal existed. With the timing corrected, the same configuration's training Sharpe is **−0.08**.
- **What this repo is.** A rebuild with explicit trade timing, parameter search on 2015–2021 only, a 2022–2025 holdout, walk-forward re-selection, significance tests, and a test suite that fails if any of the original bugs are reintroduced.
- **Result.** Out of sample, the strategy lost **1.4%** (Sharpe **−0.13**). Buy-and-hold lost 19.8% but had a *higher* Sharpe (0.33) because it took 30× the risk. A placebo test shows the signal does no better than a random shift of the weather series (**p = 0.61**). **I find no evidence that this signal predicts gas prices.**

| Out of sample: 2022-01-03 → 2025-08-08 (906 trading days) | Total return | Sharpe | Ann. vol | Max drawdown |
|---|---:|---:|---:|---:|
| **Strategy** (long-only, z > 2, lag 1, chosen on 2015–2021) | **−1.41%** | **−0.13** | 2.8% | −6.5% |
| Buy & hold NG=F | −19.84% | 0.33 | 81.9% | −83.7% |
| Buy & hold NG=F, scaled to the strategy's volatility | +3.20% | 0.33 | 2.8% | −4.7% |

![Equity curve](results/figures/equity_curve.png)

> Every number in this README is produced by `python -m gasweather run` and saved in [`results/`](results/). Nothing is typed in by hand from an old run.

---

## Contents

1. [The question](#1-the-question)
2. [Data](#2-data)
3. [Methodology](#3-methodology)
4. [Results](#4-results)
5. [How the earlier versions went wrong](#5-how-the-earlier-versions-went-wrong)
6. [Reproduce it](#6-reproduce-it)
7. [Tests](#7-tests)
8. [Limitations](#8-limitations)
9. [Future work](#9-future-work)
10. [References](#10-references)

---

## 1. The question

Heating is one of the largest seasonal drivers of natural gas demand, and the industry measures it in **heating degree days (HDD)**: how far a day's mean temperature falls below a comfort baseline. A cold snap raises HDDs, which raises gas burn, which can tighten supply and push prices up.

The hypothesis tested here is narrow:

> *After a day that is unusually cold relative to the past month, do Henry Hub front-month futures (NG=F) tend to rise over the next trading day?*

Weather comes from a single station, Vancouver International Airport (YVR), because Environment and Climate Change Canada publishes free hourly data for it. That is a weak proxy for US gas demand, and I treat it as one of the main limitations ([§8](#8-limitations)). The project is mostly about **doing the evaluation correctly**. Whether the signal is any good is a separate question, and the answer turned out to be no.

## 2. Data

| | Source | Coverage | Notes |
|---|---|---|---|
| Weather | [ECCC historical climate data](https://climate.weather.gc.ca/), station 51442 (Vancouver Intl A) | Hourly, 2015-01-01 → 2025-08-10 · 92,928 readings | Timestamps in local standard time. Rows after 2025-08-10 in the raw file are empty. |
| Prices | Yahoo Finance `NG=F`, continuous front-month | Daily close, 2014-12-01 → 2025-09-30 | **Snapshot committed** so results cannot drift when Yahoo revises history. |
| Panel | Joined on the NYMEX trading calendar | **2,667 trading days**, 2015-01-02 → 2025-08-08 | 11 days have no z-score (warm-up); the strategy is flat on those days. |

Details and data-quality checks: [`data/README.md`](data/README.md) · [`results/tables/data_quality.csv`](results/tables/data_quality.csv).

## 3. Methodology

### 3.1 Heating degree days and the anomaly score

For each calendar day *d*, the mean temperature uses hourly readings. A day with fewer than 18 of 24 readings is treated as missing; no day in this record falls below that threshold, so the rule is only a safeguard.

$$\mathrm{HDD}_d = \max\left(0,\; 18^\circ\mathrm{C} - \bar T_d\right)$$

$$z_d = \frac{\mathrm{HDD}_d - \operatorname{mean}(\mathrm{HDD}_{d-29..d})}{\operatorname{sd}(\mathrm{HDD}_{d-29..d})}$$

The window is trailing (it ends on day *d*) and needs at least 20 valid days. A large positive *z* means *colder than the past month*, not colder than the season in general.

### 3.2 Signal

| Condition (heating season, Oct–Mar only) | Long-only | Long/short |
|---|:---:|:---:|
| z > θ (unusually cold) | +1 | +1 |
| z < −θ (unusually warm) | 0 | −1 |
| otherwise, or Apr–Sep | 0 | 0 |

### 3.3 Timing: the part that matters most

```
calendar day d                 trading day d+lag              trading day d+lag+1
─────────────────────────      ─────────────────────────      ─────────────────────────
last hourly reading 23:00 PT   position set at the close  ──► return close→close earned
day's mean temp now known      using signal from day d        (P&L is dated to this day)
```

- **The lag must be ≥ 1.** A day's mean temperature isn't known until after local midnight, but NYMEX gas settles at 14:30 ET (11:30 PT). A "lag 0" trade needs a number that doesn't exist yet. The config object refuses `lag=0`.
- **P&L is dated to the day the return is realised:** `pnl[t] = position[t−1] × return[t]`. With this convention a position can't be credited with a return from before it was opened, and returns realised in 2022 can't leak into a 2021 training window.

### 3.4 Volatility targeting

A position is scaled so an active trade carries roughly 10% annualised volatility:

$$w_t = s_{d} \cdot \min\left(\frac{10\%}{\hat\sigma_t},\; 1.5\right), \qquad t = d + \text{lag}$$

where $\hat\sigma_t$ is the 20-day realised volatility of returns **up to and including day t**, all known at the close when the position is set. This is the standard volatility-managed approach (Moreira & Muir, 2017). It keeps a quiet 2019 and a wild 2022 on a comparable risk footing.

### 3.5 Costs

$$r_t = w_{t-1} R_t - c\,\lvert w_{t-1} - w_{t-2}\rvert, \qquad c = 2\text{ bps}$$

Costs are charged on **turnover**, not on every day a position is held. 2 bps is optimistic for NG futures (a single 0.1-cent tick is already ~3 bps of a 3-dollar contract, before slippage and fees), so [§4.6](#46-transaction-costs) shows results up to 20 bps.

### 3.6 Parameter selection

A grid of **24 configurations** (long-only vs long/short × θ ∈ {0.5, 1, 1.5, 2} × lag ∈ {1, 2, 3}). The configuration with the highest **training** Sharpe is selected, the same rule the original code used. Test-period metrics for all 24 are recorded afterwards, only to measure overfitting.

### 3.7 Validation

| Check | What it answers |
|---|---|
| **Holdout.** Select on 2015–2021, evaluate once on 2022-01 → 2025-08 | Does the chosen configuration work on data it never saw? |
| **Walk-forward.** Each January from 2018, re-select on all prior years and trade the next year | Does the *selection procedure* work, not just one lucky pick? |
| **Probabilistic Sharpe** (Bailey & López de Prado, 2012) | Is a Sharpe distinguishable from zero given sample length, skew and fat tails? |
| **Deflated Sharpe** (Bailey & López de Prado, 2014) | Does the best of 24 trials beat the best you'd expect *by luck*? |
| **Stationary bootstrap** (Politis & Romano, 1994) | How wide is the uncertainty around the test Sharpe? |
| **Placebo.** Circularly shift the weather series against prices 1,000 times | Does the real signal beat versions with the same persistence and seasonality but no link to prices? |
| **Model-free signal check** | Does z rank-correlate with next-day returns at all, before any trading rules? |
| **Risk-matched benchmark** | Is "beat buy & hold" just a statement about taking less risk? |

## 4. Results

### 4.1 Holdout performance

Selected on 2015–2021: **long-only, z > 2, lag 1**.

| Period | Series | Total return | CAGR | Ann. vol | Sharpe | Max DD | Exposure | Entries |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train 2015–2021 | Strategy | +16.14% | +2.16% | 2.43% | 0.89 | −3.06% | 3.8% | 35 |
| | Buy & hold | +29.11% | +3.72% | 51.08% | 0.33 | −69.36% | | |
| | Buy & hold, vol-matched | +5.47% | +0.76% | 2.43% | 0.33 | −4.49% | | |
| **Test 2022–2025** | **Strategy** | **−1.41%** | **−0.39%** | 2.80% | **−0.13** | −6.49% | 4.4% | 20 |
| | Buy & hold | −19.84% | −5.97% | 81.93% | 0.33 | −83.73% | | |
| | Buy & hold, vol-matched | +3.20% | +0.88% | 2.80% | 0.33 | −4.65% | | |

Two things are easy to misread here:

- **"Lost 1.4% while buy & hold lost 19.8%" is not a win.** The strategy is in the market 4.4% of days and runs at 2.8% volatility; buy & hold runs at 82%. Held at the same risk, buy & hold returned **+3.2%**.
- **Buy & hold has a positive Sharpe but a negative return.** At 82% volatility, compounding drag (about σ²/2 ≈ 34% a year) outweighs a positive average daily return. Sharpe measures the average; total return measures the compounded path.

### 4.2 Is anything statistically significant?

| Test | Result | Reading |
|---|---:|---|
| Train probabilistic Sharpe | 0.998 | Taken alone, the training Sharpe looks real… |
| Train **deflated** Sharpe (24 trials, luck hurdle 0.55) | **0.87** | …but once you account for searching 24 configurations, it misses the usual 0.95 bar |
| Test probabilistic Sharpe | 0.40 | No evidence the test Sharpe is above zero |
| Test Sharpe, 95% bootstrap CI | [−1.13, +1.07] | Too few trades to pin down even the sign |
| **Placebo** (1,000 shifted weather series) | **p = 0.61** · placebo median Sharpe 0.05 | The real weather does *worse* than a typical placebo |

![Bootstrap](results/figures/bootstrap_sharpe.png)

### 4.3 Overfitting: does training rank predict test rank?

![Train vs test](results/figures/train_vs_test.png)

The **three best configurations in training all have negative test Sharpes** (−0.13, −0.18, −0.02). Across all 24, 14 lose money out of sample, the median test Sharpe is −0.11, and the rank correlation between train and test Sharpe is only +0.22. Choosing the best training Sharpe mostly selected for noise.

### 4.4 Does the signal carry information at all?

Before any trading rules: heating-season HDD z-scores against the next *tradable* one-day return (the return a lag-1 position earns).

![Signal buckets](results/figures/signal_buckets.png)

| | Spearman IC | t-stat | n |
|---|---:|---:|---:|
| Train 2015–2021 | +0.049 | 1.45 | 861 |
| Test 2022–2025 | **−0.046** | −0.95 | 437 |

The only bucket that looked useful in training was **z > 2** (+106 bps, CI barely above zero). That's the configuration the grid selected, and one bucket out of six clearing zero at 95% is about what chance produces. In the test period that bucket averages **−10 bps**, and the correlation flips sign.

### 4.5 Walk-forward

![Walk-forward](results/figures/walk_forward.png)

The selection rule picked the **same configuration every year**, so the problem isn't unstable parameters.

| 2018-01-02 → 2025-08-08 | Total return | Sharpe | Max DD |
|---|---:|---:|---:|
| Walk-forward strategy | +9.64% | 0.44 | −6.49% |
| Buy & hold, vol-matched | +7.35% | 0.34 | −5.57% |

This is the best-looking number in the project, so it got the most scrutiny:

- **Almost all of it comes from a few days.** The best day was **2018-11-14**, when NG futures jumped about 18% during a cold snap. **Leave out the 5 best of 1,914 days and the total return goes from +9.6% to −0.2%.**
- **It's all in 2018–2021** (+11.2%). In **2022–2025** the walk-forward returned −1.4%.
- **It isn't significant:** probabilistic Sharpe 0.90, 95% bootstrap CI [−0.44, +1.21].

My reading: the signal sometimes catches a genuine, extreme weather-driven move, but too rarely and unreliably to show up as an edge.

### 4.6 Transaction costs

| Cost per unit turnover | 0 bps | 2 bps | 5 bps | 10 bps | 20 bps |
|---|---:|---:|---:|---:|---:|
| Test Sharpe | −0.12 | −0.13 | −0.14 | −0.17 | −0.22 |
| Test return | −1.30% | −1.41% | −1.56% | −1.82% | −2.34% |

The strategy trades rarely, so costs aren't what's hurting it. It loses money before costs too.

---

## 5. How the earlier versions went wrong

The project went through three versions before this one. Their code is preserved **unmodified** in [`legacy/`](legacy/), and [`src/gasweather/legacy.py`](src/gasweather/legacy.py) re-implements them line for line. **Re-running them on the committed data reproduces the numbers they originally saved exactly** (e.g. v1 train Sharpe 0.906133, v2 test return +3.78%). So the arithmetic in the old code was right. What was wrong was the *timing*.

| Version | What it did | Reported | What was wrong |
|---|---|---|---|
| v0 | Long UNG ETF after a 5 °C drop vs 7-day mean | Strategy −21.9% vs UNG −94.5% | Same-day weather (not observable at the close); "beat" an ETF that loses value to futures roll costs |
| v1 | HDD z-score, 24-config grid, train/test split | Train Sharpe **0.91** (z > 2, lag 5) | **Look-ahead in lag**; cost charged every day held; equity chart reset at the split |
| v2 | + volatility targeting, long/short, heating season | Train 0.75, test **+3.78%** | Same lag bug in the search; volatility window included the traded return; lag 0 chosen; crashes on current yfinance |
| **v3** (this repo) | Causal timing, holdout + walk-forward, significance tests, test suite | Test **−1.41%**, Sharpe −0.13 | See [§8](#8-limitations) |

### The look-ahead bug

```python
ret1  = close.pct_change().shift(-1)   # row t holds the return from close t to close t+1
trade = signal * ret1.shift(lag)       # row t now holds the return from t-lag to t-lag+1
```

`shift(+lag)` moves values **down** the table, so each signal is paired with a return from `lag` days *earlier*. Put the other way round, the position on day τ is set using the weather on day τ + lag. The longer the lag, the further ahead it looks, which is exactly why the grid ranked lags 4 and 5 highest:

![Lookahead bug](results/figures/lookahead_bug.png)

### Fixing the bugs one at a time

Each row adds one fix to the row above, reruns the original grid search on the training data, and evaluates the selection on the test period ([`results/tables/legacy_ablation.csv`](results/tables/legacy_ablation.csv)):

| | Step | Selected | Train Sharpe | Test Sharpe | Test return |
|---|---|---|---:|---:|---:|
| v1 | as written | z > 2, lag 5 | 0.91 | 0.05 | −5.16% |
| | lag direction fixed | z > 0.5, lag 3 | 0.80 | 0.46 | +44.96% |
| | + costs on turnover | z > 0.5, lag 3 | 0.83 | 0.47 | +48.62% |
| | + lag ≥ 1 | *(unchanged)* | 0.83 | 0.47 | +48.62% |
| v2 | as written | long/short, z > 1, **lag 0** | 0.75 | 0.24 | +3.78% |
| | vol window excludes the traded return | *(unchanged)* | 0.70 | 0.30 | +5.21% |
| | + lag direction fixed | long-only, z > 2, lag 1 | 0.90 | −0.13 | −1.41% |
| | + lag ≥ 1 | *(unchanged)* | 0.90 | −0.13 | −1.41% |

Two rows need a closer look:

- **Corrected v1 (+48.6%) looks like a success. It isn't.** It's long NG on about 30% of days, all year, with no volatility control, in a period where just holding NG had a positive Sharpe. Shuffled weather earns most of that too: against 1,000 placebo weather series the median Sharpe is 0.18 and the real signal gets **p = 0.23**. In training, lag 3 was an isolated spike (mean Sharpe 0.76 against 0.26–0.35 for its neighbours), with no economic reason for a three-day delay. Its −39% drawdown is also far outside anything v2 was designed for.
- **v2's chosen configuration does only as well as it does because of lag 0.** At lag 0 it earns +3.8–5.2% in the test period, but that trade needs the day's average temperature before the day is over. At lag 1, the earliest implementable timing, the same configuration returns **−7.6% (Sharpe −0.42)** ([grid](results/tables/grid_search.csv)).

The full write-up, including smaller issues, is in **[`docs/AUDIT.md`](docs/AUDIT.md)**.

---

## 6. Reproduce it

Requires Python 3.9+. Everything runs offline from the committed data in about 15 seconds.

```bash
git clone https://github.com/kalnajja/gas-trading.git
cd gas-trading
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m gasweather run      # regenerates every table, figure and results/metrics.json
pytest                        # 27 tests
```

Or use `make setup`, `make run`, `make test`.

Refresh the raw data (optional; results will change slightly when the snapshot changes):

```bash
python -m gasweather download-weather   # ECCC hourly observations, one request per month
python -m gasweather download-prices    # Yahoo Finance NG=F daily
```

### Repository layout

```
gas-trading/
├── data/raw/                  weather + price snapshots (inputs, never modified by code)
├── src/gasweather/
│   ├── config.py              paths, constants, StrategyConfig (rejects lag < 1)
│   ├── data.py                hourly → daily → HDD z-score; trading-day panel
│   ├── backtest.py            signal, volatility targeting, P&L (the timing lives here)
│   ├── metrics.py             Sharpe, drawdown, PSR, deflated Sharpe, stationary bootstrap
│   ├── validation.py          grid search, holdout, walk-forward, placebo, signal diagnostics
│   ├── legacy.py              faithful v1/v2 re-implementations + bug-by-bug ablation
│   ├── plots.py               figures
│   ├── pipeline.py            the full study: `python -m gasweather run`
│   └── download.py            data refresh
├── tests/                     no-look-ahead properties, metrics, legacy reproduction
├── results/
│   ├── figures/               charts used in this README
│   ├── tables/                every table as CSV
│   └── metrics.json           every headline number
├── legacy/                    v0–v2 scripts and their original outputs, unmodified
└── docs/AUDIT.md              detailed audit of the earlier versions
```

## 7. Tests

The test suite ([`tests/`](tests/)) encodes the properties the earlier versions broke:

- **Positions ignore the future.** Scrambling every price and temperature after date *T* leaves all positions up to *T* unchanged.
- **Exact timing.** A single cold day with lag *L* produces a position on day +*L* and P&L on day +*L*+1, and nowhere else.
- **Volatility scaling ignores tomorrow.** A shock to tomorrow's return doesn't change today's position size.
- **A world only look-ahead can exploit.** The test builds synthetic markets where returns follow the weather *two days ahead*. The original v1 alignment earns a Sharpe above 3 there; the engine earns roughly zero at every lag.
- **Costs apply to turnover, not holding.**
- **Walk-forward choices only use the past.** Tampering with later years doesn't change earlier selections.
- **Legacy reproduction.** The re-implemented v1/v2 regenerate the originally saved numbers to 1e-6.

I also checked that the tests actually catch these bugs. Putting each original bug back into `backtest.py` (dropping the position shift, reversing the lag direction, leaking tomorrow into the volatility window, charging costs every day) makes the suite fail every time.

## 8. Limitations

- **Probably the wrong weather.** This uses *observed* temperature at *one Canadian station*. Henry Hub prices respond to US population-weighted demand (the Midwest and Northeast), and above all to **forecasts**. By the time a cold day has happened, the market has usually been trading the 6–10 day outlook for a week. A null result is roughly what theory predicts.
- **Continuous front-month prices.** `NG=F` rolls between contracts, so some daily "returns" include a roll jump nobody could trade, and buy-and-hold on it isn't an investable benchmark.
- **Very few trades.** The selected strategy entered 20 positions in 3.6 years of test data, so every performance estimate has wide error bars. It can't be shown to be good *or* bad with confidence, and the bootstrap interval says as much.
- **Researcher degrees of freedom.** The grid is fixed in advance, but design choices inherited from v2 (18 °C base, 30-day window, Oct–Mar season, 10% vol target) were made by someone who had already seen full-sample results from earlier versions. The 2022–2025 test set isn't perfectly untouched.
- **Execution is simplified.** Daily closes only; no bid-ask spread model, slippage, margin, or contract-specific settlement; 2 bps flat costs.
- **Sharpe excludes interest.** Futures returns are treated as excess returns; interest earned on margin collateral is ignored.

## 9. Future work

- **Use the variable the market actually trades:** changes in forecast population-weighted US HDDs (NOAA CPC degree-day outlooks, GFS/ECMWF ensemble revisions) rather than observed local temperature.
- **Condition on storage.** Weather surprises should matter more when EIA weekly storage is tight relative to its five-year average.
- **Trade real contracts.** Individual NYMEX contract months or winter-strip spreads, with proper roll handling instead of a stitched continuous series.
- **Stronger cross-validation.** Combinatorially purged cross-validation (López de Prado, 2018) to get a distribution of out-of-sample results instead of one path.
- **Revisit same-day execution properly.** Use intraday temperatures available before the 14:30 ET settlement, rather than a full-day mean that isn't available yet.

## 10. References

- Bailey, D. H., & López de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
- Bailey, D. H., & López de Prado, M. (2014). The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
- Harvey, C. R., & Liu, Y. (2015). Backtesting. *Journal of Portfolio Management*, 42(1), 13–28.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611–1644.
- Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.

Weather data: Environment and Climate Change Canada, used under the Open Government Licence – Canada. Price data: Yahoo Finance.

---

*A personal research project, not investment advice. MIT licensed.*
