"""Refresh the raw data snapshots in data/raw/. Not needed to reproduce the results, since both files are committed."""
from __future__ import annotations

import time
from datetime import date
from io import StringIO

import pandas as pd
import requests

from . import config as C

ECCC_URL = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
KEEP = ["DateTime", "Temp (°C)", "Rel Hum (%)", "Wind Spd (km/h)", "Stn Press (kPa)", "Weather"]


def download_weather(start_year: int = 2015, end: date | None = None, station_id: int = C.ECCC_STATION_ID) -> pd.DataFrame:
    """Hourly observations, one ECCC bulk-CSV request per month. Stops at the current month."""
    end = end or date.today()
    frames = []
    for year in range(start_year, end.year + 1):
        for month in range(1, 13):
            if (year, month) > (end.year, end.month):
                break
            params = {"format": "csv", "stationID": station_id, "timeframe": 1, "Year": year, "Month": month}
            r = requests.get(ECCC_URL, params=params, headers={"User-Agent": "gasweather-research"}, timeout=60)
            r.raise_for_status()
            df = pd.read_csv(StringIO(r.text), dtype=str)
            df.columns = [c.replace("﻿", "").strip() for c in df.columns]
            dt_col = next(c for c in df.columns if "date" in c.lower() and "time" in c.lower())
            df["DateTime"] = pd.to_datetime(df[dt_col], errors="coerce")
            frames.append(df.dropna(subset=["DateTime"])[[c for c in KEEP if c in df.columns]])
            time.sleep(0.2)
    weather = pd.concat(frames, ignore_index=True).sort_values("DateTime")
    return weather[weather[C.TEMP_COL].notna()]


def download_prices(start: str = "2014-12-01", end: str | None = None, ticker: str = C.TICKER) -> pd.DataFrame:
    import yfinance as yf

    px = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False, threads=False)
    if px.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    if isinstance(px.columns, pd.MultiIndex):  # recent yfinance returns (field, ticker) columns
        px.columns = px.columns.get_level_values(0)
    px = px[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower)
    px.index.name = "date"
    return px
