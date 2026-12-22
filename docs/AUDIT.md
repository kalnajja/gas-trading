# Audit of v0–v2

Problems found in the original scripts in [`legacy/`](../legacy/) and how they were fixed. Numbers come from `python -m gasweather run` ([`results/tables/legacy_*.csv`](../results/tables/)).

The originals were re-implemented in [`src/gasweather/legacy.py`](../src/gasweather/legacy.py) and reproduce their saved outputs exactly:

| Quantity | Saved | Reproduced |
|---|---:|---:|
| v1 best train Sharpe | 0.906133 | 0.906133 |
| v2 best train Sharpe | 0.747865 | 0.747865 |
| v1 test total return | −5.1554% | −5.1554% |
| v2 test total return | +3.7815% | +3.7815% |

## Summary

| # | Issue | Versions | Severity |
|---|---|---|---|
| 1 | Lag applied in the wrong direction (look-ahead) | v1, v2 | Critical |
| 2 | Same-day weather used at the same day's close (lag 0) | v0, v2 | Critical |
| 3 | Volatility window included the traded return | v2 | High |
| 4 | Equity curve reset at the train/test split | v1, v2 | High |
| 5 | No adjustment for searching 24 configurations | v1, v2 | High |
| 6 | Buy & hold compared at very different risk | v0–v2 | Medium |
| 7 | Costs charged every day a position was held | v1 | Medium |
| 8 | "Trades" counted days in position | v1 | Low |
| 9 | v2 crashes with current yfinance | v2 | Medium |
| 10 | Saved v2 grid came from a different script version | v2 | Low |
| 11 | Single split described as walk-forward | v1, v2 | Low |
| 12 | Benchmark on a decaying ETF (UNG) | v0 | Medium |

## 1. Look-ahead through the lag

v1 (`legacy/v1_hdd_ng_backtest.py`, lines 59 and 78):

```python
ret1 = s.pct_change().shift(-1)           # row t: return from close t to close t+1
trade = signal.astype(float) * ret1.shift(lag)
```

`shift(k)` with positive `k` moves values down, so row t gets the return from row t − k, which happened before the signal. The correct direction is `ret1.shift(-lag)`.

Mean training Sharpe by lag:

| lag | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| as written | 0.31 | 0.19 | 0.14 | 0.37 | 0.75 | 0.75 |
| corrected | 0.31 | 0.35 | 0.31 | 0.76 | 0.26 | −0.03 |

Lag 0 is the same in both rows, as expected. v1's selected configuration (z > 2, lag 5) goes from a training Sharpe of 0.91 to −0.08. v2 has the same expression; it selected lag 0, but the bug still decided the search.

**Fix:** `backtest.py` shifts the signal, never the returns, and dates P&L to the day the return is realised. `tests/test_no_lookahead.py` checks this on synthetic data.

## 2. Same-day execution

At lag 0, a position set at the close of day t uses day t's mean temperature, which is only known after 23:00 PT. NYMEX gas settles at 14:30 ET (11:30 PT).

| v2 config (long/short, z > 1) | Test Sharpe | Test return |
|---|---:|---:|
| lag 0 (not implementable) | 0.24 | +3.8% |
| lag 1 (corrected engine) | −0.42 | −7.6% |

**Fix:** `StrategyConfig` rejects lag < 1.

## 3. Volatility window

v2 used `ret1.rolling(lb).std()`, where `ret1[t]` is the return from t to t+1. At lag 0 this leaks the traded return into sizing. Removing it changes v2's test Sharpe from 0.24 to 0.30.

**Fix:** `backtest.trailing_vol` uses backward-looking returns only.

## 4. Equity curve reset

Both scripts restarted the test equity curve at 1.0, which drew a fake −54% (v1) and −20% (v2) drop at 2022-01-03.

**Fix:** one continuous P&L series.

## 5. Multiple comparisons

Picking the best of 24 configurations inflates the training Sharpe. For the corrected engine, the probabilistic Sharpe is 0.998 but the deflated Sharpe is 0.87, below 0.95. The three best training configurations all have negative test Sharpes.

**Fix:** deflated Sharpe, bootstrap and placebo tests run every time.

## 6. Benchmarks

In the test period the strategy runs at 2.8% volatility and NG=F at 82%. Scaled to the same volatility, buy & hold returned +3.2% vs the strategy's −1.4%. v0's UNG benchmark lost 94.5% through roll costs, so almost any rule "beats" it.

**Fix:** every table includes a volatility-matched buy & hold row.

## 7–8. Costs and trade counts (v1)

v1 charged costs every day a position was held and reported days in position as "trades". Fixing the cost model changes v1's training Sharpe from 0.80 to 0.83 after the lag fix.

**Fix:** costs on turnover; exposure and entries reported separately.

## 9–10. Reproducibility (v2)

Current yfinance returns MultiIndex columns, so v2's `rename("ret1")` raises a `TypeError`. The saved `v2_grid_train.csv` has columns (`thresh`, `short`) that the supplied script doesn't write.

**Fix:** prices are read from a committed snapshot; the downloader flattens MultiIndex columns.

## 11. Walk-forward

v1 and v2 used one fixed split. The current version has both a holdout and a walk-forward that re-selects every January from 2018.

## Corrected v1

With only the lag fixed, v1 selects z > 0.5, lag 3 and returns +48.6% (Sharpe 0.47) in the test period. This isn't evidence of a signal:

- It is long NG=F on about 30% of days with no volatility control, while NG=F itself had a positive Sharpe.
- Placebo p = 0.23 (median placebo Sharpe 0.18).
- Lag 3 is an isolated spike in training with no economic reason behind it.
- Max drawdown −39%.

## Other notes

- The weather file has empty rows from 2025-08-11 because the old downloader requested future months. The new downloader stops at the current month.
- `NG=F` is a stitched series; 15 days move more than ±15%, partly from contract rolls.
