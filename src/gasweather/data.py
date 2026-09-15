"""Load raw weather and prices and assemble the daily research panel.

Panel convention (one row per NYMEX trading day t):
    close         settlement/close price on t
    ret           simple return from close(t-1) to close(t)   -- known at close t
    temp_c        mean hourly temperature on calendar day t (NaN if too few readings)
    hdd           heating degree days on day t
    hdd_z         z-score of hdd against the trailing 30-calendar-day window ending on t
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def load_hourly_weather(path: Path = C.WEATHER_CSV) -> pd.DataFrame:
    w = pd.read_csv(path, parse_dates=["DateTime"])
    if C.TEMP_COL not in w.columns:
        raise ValueError(f"expected column {C.TEMP_COL!r} in {path}; found {list(w.columns)}")
    return w


def daily_temperature(hourly: pd.DataFrame, min_obs: int = C.MIN_HOURLY_OBS) -> pd.Series:
    """Daily mean temperature, NaN on days with fewer than `min_obs` hourly readings."""
    t = hourly.set_index("DateTime")[C.TEMP_COL].astype(float).resample("D")
    return t.mean().where(t.count() >= min_obs).rename("temp_c")


def hdd_features(
    temp_c: pd.Series,
    base_c: float = C.BASE_TEMP_C,
    window: int = C.Z_WINDOW,
    min_periods: int = C.Z_MIN_PERIODS,
) -> pd.DataFrame:
    """HDD and its trailing z-score. Every value on day t uses data up to and including t."""
    hdd = (base_c - temp_c).clip(lower=0.0).rename("hdd")
    roll = hdd.rolling(window, min_periods=min_periods)
    z = ((hdd - roll.mean()) / roll.std().replace(0.0, np.nan)).rename("hdd_z")
    return pd.concat([temp_c, hdd, z], axis=1)


def load_close(path: Path = C.PRICES_CSV) -> pd.Series:
    px = pd.read_csv(path, parse_dates=["date"], index_col="date")
    return px["close"].astype(float).rename("close")


def make_panel(hourly: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    """Join weather features onto the trading calendar, ending with the weather record."""
    feats = hdd_features(daily_temperature(hourly))
    first_weather_day, last_weather_day = feats["temp_c"].first_valid_index(), feats["temp_c"].last_valid_index()

    close = close.sort_index()
    panel = pd.DataFrame({"close": close, "ret": close.pct_change()})
    panel = panel.join(feats, how="left")
    panel = panel.loc[first_weather_day:last_weather_day].dropna(subset=["ret"])
    panel.index.name = "date"
    return panel


def load_panel(weather_csv: Path = C.WEATHER_CSV, prices_csv: Path = C.PRICES_CSV) -> pd.DataFrame:
    return make_panel(load_hourly_weather(weather_csv), load_close(prices_csv))


def data_quality(hourly: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Coverage numbers worth knowing before trusting any result."""
    temps = hourly.set_index("DateTime")[C.TEMP_COL]
    per_day = temps.resample("D").count()
    last_obs = temps.last_valid_index()
    per_day = per_day.loc[:last_obs]
    rows = [
        ("hourly rows in file", len(hourly)),
        ("hourly rows with a temperature", int(temps.notna().sum())),
        ("first temperature reading", str(temps.first_valid_index())),
        ("last temperature reading", str(last_obs)),
        ("calendar days in record", len(per_day)),
        ("days with 0 readings", int((per_day == 0).sum())),
        (f"days with < {C.MIN_HOURLY_OBS} readings (treated as missing)", int((per_day < C.MIN_HOURLY_OBS).sum())),
        ("trading days in panel", len(panel)),
        ("trading days with no HDD z-score (strategy flat)", int(panel["hdd_z"].isna().sum())),
        ("panel start", str(panel.index.min().date())),
        ("panel end", str(panel.index.max().date())),
        ("NG=F daily moves larger than 15%", int((panel["ret"].abs() > 0.15).sum())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])
