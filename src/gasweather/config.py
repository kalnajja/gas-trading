"""Paths, feature constants, and the strategy parameter object."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
WEATHER_CSV = DATA_RAW / "vancouver_yvr_hourly_weather.csv"
PRICES_CSV = DATA_RAW / "ng_f_yahoo_daily.csv"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# ---- data / feature construction -------------------------------------------
ECCC_STATION_ID = 51442          # Vancouver Intl A (YVR), Environment and Climate Change Canada
TICKER = "NG=F"                  # Henry Hub natural gas, continuous front-month (Yahoo Finance)
TEMP_COL = "Temp (°C)"
BASE_TEMP_C = 18.0               # HDD base temperature (18 °C ≈ 65 °F)
MIN_HOURLY_OBS = 18              # a day needs >= 18 of 24 hourly readings for a valid mean
Z_WINDOW = 30                    # rolling window (calendar days) for the HDD z-score
Z_MIN_PERIODS = 20
TRADING_DAYS = 252

# ---- evaluation design -----------------------------------------------------
TRAIN_END = "2021-12-31"         # parameters are chosen using returns realised on or before this date
TEST_START = "2022-01-01"        # single out-of-sample holdout: 2022-01 -> end of weather data
WALK_FORWARD_FIRST_YEAR = 2018   # first walk-forward test year (needs >= 3 years of history)

# Search space. v2 searched lags {0, 1, 2}; lag 0 is not implementable (see README),
# so the causal search keeps three lags but starts at 1.
GRID = {
    "long_short": (False, True),
    "z_threshold": (0.5, 1.0, 1.5, 2.0),
    "lag": (1, 2, 3),
}


@dataclass(frozen=True)
class StrategyConfig:
    """Everything that defines one variant of the strategy.

    z_threshold  enter when |HDD z-score| exceeds this
    long_short   also go short on unusually warm days (z < -threshold)
    lag          trading days between the weather date and the close at which the
                 position is established. Must be >= 1: a day's mean temperature is
                 only known after local midnight, long after the NYMEX settlement.
    """

    z_threshold: float = 1.0
    long_short: bool = True
    lag: int = 1
    heating_months: Tuple[int, ...] = (10, 11, 12, 1, 2, 3)
    target_vol: float = 0.10      # annualised volatility target for an active position
    vol_lookback: int = 20        # trading days of trailing realised volatility
    max_leverage: float = 1.5
    cost_bps: float = 2.0         # charged on every unit of turnover

    def __post_init__(self) -> None:
        if self.lag < 1:
            raise ValueError("lag must be >= 1; a same-day signal is not observable at the close")

    @property
    def label(self) -> str:
        kind = "long/short" if self.long_short else "long-only"
        return f"{kind}, |z|>{self.z_threshold:g}, lag {self.lag}"
