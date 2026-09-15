# Legacy versions (v0–v2)

The original scripts, preserved **exactly as written** so the project's progression is visible. They aren't used by the current code and aren't expected to run unmodified (v2 crashes with current yfinance). See [`docs/AUDIT.md`](../docs/AUDIT.md) for what's wrong with each and [`src/gasweather/legacy.py`](../src/gasweather/legacy.py) for faithful re-implementations that reproduce their saved outputs.

| Version | Files | Idea | Saved headline | Main problems |
|---|---|---|---|---|
| **v0** | `v0_weather_ng_check.py`, `v0_inspect_signals.py` | Long the UNG ETF the day after the temperature is > 5 °C below its 7-day mean | Strategy −21.9% vs UNG −94.5% (`outputs/v0_equity_curves.png`) | Same-day weather at the same close; benchmark decays through roll costs; x-axis is row number, not date |
| **v1** | `v1_hdd_ng_backtest.py` | HDD 30-day z-score on NG=F, 24-configuration grid, train ≤ 2021 / test ≥ 2022 | Train Sharpe 0.91 (z > 2, lag 5) | `ret1.shift(lag)` look-ahead; cost charged every day held; equity resets at split |
| **v2** | `v2_hdd_ng_backtest.py` | + 10% volatility target, long/short, Oct–Mar only | Train Sharpe 0.75, test +3.8% (long/short, z > 1, lag 0) | Same look-ahead in the search; vol window includes traded return; lag 0 not implementable |
| helper | `CSVGetter.py` | ECCC hourly weather downloader | — | Requested future months (empty rows) |

`outputs/` holds the CSVs and charts these scripts produced in August 2025, unmodified.

The current version (v3) is the package in [`src/gasweather/`](../src/gasweather/).
