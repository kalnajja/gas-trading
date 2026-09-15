"""Signal, position sizing, and P&L.

Timing, stated once and enforced here:

    weather day s  --lag-->  position set at close of trading day t = s + lag
                             held over day t+1, earning ret(t+1)

P&L is indexed by the day the return is *realised*, so `pnl[t] = held[t] * ret[t]`
with `held[t] = position[t-1]`. A position can never be paid a return that
happened before it existed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TRADING_DAYS, StrategyConfig


def raw_signal(panel: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """+1 on unusually cold heating-season days, -1 on unusually warm ones (if long/short)."""
    z = panel["hdd_z"]
    sig = (z > cfg.z_threshold).astype(float)
    if cfg.long_short:
        sig = sig - (z < -cfg.z_threshold).astype(float)
    in_season = panel.index.month.isin(cfg.heating_months)
    return sig.where(in_season, 0.0).rename("signal")


def trailing_vol(ret: pd.Series, lookback: int) -> pd.Series:
    """Annualised realised volatility using returns up to and including day t."""
    return ret.rolling(lookback).std() * np.sqrt(TRADING_DAYS)


def target_positions(panel: pd.DataFrame, cfg: StrategyConfig) -> pd.Series:
    """Position decided at the close of each day, in units of notional / capital."""
    sig = raw_signal(panel, cfg).shift(cfg.lag).fillna(0.0)
    vol = trailing_vol(panel["ret"], cfg.vol_lookback).replace(0.0, np.nan)
    scale = (cfg.target_vol / vol).clip(upper=cfg.max_leverage).fillna(0.0)
    return (sig * scale).rename("position")


def pnl_from_positions(panel: pd.DataFrame, positions: pd.Series, cost_bps: float) -> pd.DataFrame:
    """Daily P&L indexed by realisation date."""
    positions = positions.reindex(panel.index).fillna(0.0)
    held = positions.shift(1).fillna(0.0)
    turnover = held.diff().abs()
    turnover.iloc[0] = abs(held.iloc[0])
    gross = held * panel["ret"]
    cost = turnover * cost_bps * 1e-4
    return pd.DataFrame(
        {"held": held, "gross": gross, "cost": cost, "net": gross - cost, "market": panel["ret"]}
    )


def run_backtest(panel: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Positions are computed on the full panel (every input is trailing), then slice by date."""
    return pnl_from_positions(panel, target_positions(panel, cfg), cfg.cost_bps)
