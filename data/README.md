# Data

Both inputs are committed as snapshots, so the study reproduces offline and results don't drift when a provider revises its history. Code only reads from `raw/`; it never writes there except through the explicit `download-*` commands.

## `raw/vancouver_yvr_hourly_weather.csv`

- **Source:** Environment and Climate Change Canada, historical climate data, bulk CSV endpoint, station ID 51442 (VANCOUVER INTL A), hourly timeframe.
- **Licence:** Open Government Licence – Canada.
- **Columns:** `DateTime` (local standard time, no DST), `Temp (°C)`, `Rel Hum (%)`, `Wind Spd (km/h)`, `Stn Press (kPa)`, `Weather`.
- **Coverage:** 2015-01-01 00:00 → 2025-08-10 23:00 with temperatures (92,928 of 96,432 rows). Rows from 2025-08-11 onward are empty because the original downloader requested future months; the loader ignores them.
- **Quality:** within the covered period, no calendar day has fewer than 18 hourly temperature readings.
- **Refresh:** `python -m gasweather download-weather`

## `raw/ng_f_yahoo_daily.csv`

- **Source:** Yahoo Finance via `yfinance`, ticker `NG=F` (NYMEX Henry Hub natural gas, continuous front-month).
- **Columns:** `date`, `open`, `high`, `low`, `close`, `volume`.
- **Coverage:** 2014-12-01 → 2025-09-30, snapshot taken September 2026.
- **Caveats:** a stitched front-month series. Returns across contract rolls include price jumps that weren't tradeable; 15 trading days in the study window move more than ±15%. Yahoo's "close" isn't necessarily the official NYMEX settlement.
- **Refresh:** `python -m gasweather download-prices`

Derived data-quality figures are written to [`results/tables/data_quality.csv`](../results/tables/data_quality.csv) on every run.
