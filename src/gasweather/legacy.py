"""Reproduce the v1 and v2 backtests exactly as originally written, then remove their bugs one at a time.

The original scripts are preserved unmodified in legacy/. The functions below are line-for-line
equivalents that read the committed data snapshot instead of calling yfinance (whose MultiIndex
columns now crash v2). `reproduce_saved_outputs` checks that they regenerate the numbers saved in
legacy/outputs/, so every later comparison starts from what the original code actually produced.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from . import config as C
from .data import load_close, load_hourly_weather
from .metrics import summarize

HEAT = {10, 11, 12, 1, 2, 3}


def legacy_frame() -> pd.DataFrame:
    w = load_hourly_weather()
    d = w.set_index("DateTime").resample("D").agg({C.TEMP_COL: "mean"}).rename(columns={C.TEMP_COL: "temp"})
    d["HDD"] = (C.BASE_TEMP_C - d["temp"]).clip(lower=0.0)
    m = d["HDD"].rolling(30, min_periods=20).mean()
    s = d["HDD"].rolling(30, min_periods=20).std().replace(0, np.nan)
    d["z"] = (d["HDD"] - m) / s
    d["heat"] = d.index.month.isin(HEAT).astype(int)
    d = d.dropna(subset=["z"])
    close = load_close().loc["2015-01-01":]
    df = d.join(close.rename(C.TICKER)).join(close.pct_change().shift(-1).rename("ret1")).dropna(subset=["ret1"])
    return df


def _stats(r: pd.Series) -> Dict[str, float]:
    """The originals' metric: ddof=0 Sharpe on NaN-dropped returns."""
    r = r.dropna()
    eq = (1 + r).cumprod()
    vol = r.std(ddof=0)
    return {"sharpe": float(r.mean() / vol * np.sqrt(252)) if vol > 0 else np.nan,
            "total_return": float(eq.iloc[-1] - 1), "max_drawdown": float((eq / eq.cummax() - 1).min())}


# --------------------------------------------------------------------------- v1
def v1_returns(df, th, lag, lag_fixed=False, turnover_costs=False, cost_bps=2.0):
    sig = (df["z"] > th).astype(float)
    ret = df["ret1"].shift(-lag if lag_fixed else lag)        # original: shift(+lag) -> a past return
    cost_base = sig.diff().abs().fillna(sig.abs()) if turnover_costs else sig   # original: charged daily
    return sig * ret - cost_bps * 1e-4 * cost_base


def v1_run(df, lags, lag_fixed=False, turnover_costs=False) -> Dict:
    tr, te = df.loc[: C.TRAIN_END], df.loc[C.TEST_START:]
    grid = []
    for th in (0.5, 1.0, 1.5, 2.0):
        for lag in lags:
            grid.append({"th": th, "lag": lag, **_stats(v1_returns(tr, th, lag, lag_fixed, turnover_costs))})
    g = pd.DataFrame(grid).sort_values(["sharpe", "total_return"], ascending=False)
    best = g.iloc[0]
    test = _stats(v1_returns(te, best.th, int(best.lag), lag_fixed, turnover_costs))
    return {"selected": f"long-only, z>{best.th:g}, lag {int(best.lag)}", "train_sharpe": best.sharpe,
            "train_return": best.total_return, "test_sharpe": test["sharpe"],
            "test_return": test["total_return"], "test_max_dd": test["max_drawdown"], "grid": g}


# --------------------------------------------------------------------------- v2
def v2_signal(df, th, short_ok):
    s = (df["z"] > th).astype(int)
    if short_ok:
        s = s - (df["z"] < -th).astype(int)
    return s * df["heat"]


def v2_returns(df, th, short_ok, lag, lag_fixed=False, causal_vol=False):
    sig = v2_signal(df, th, short_ok)
    # The position is opened at close t+lag. The original window ends at ret1[t] (t -> t+1), which is only
    # a leak when lag = 0. The causal window ends at the last return known at the moment of entry.
    vol_src = df["ret1"].shift(1 - lag if lag_fixed else 1) if causal_vol else df["ret1"]
    vol = (vol_src.rolling(20).std() * np.sqrt(252)).replace(0, np.nan)
    pos = sig.astype(float) * (0.10 / vol).clip(upper=1.5).fillna(0.0)
    turn = pos.diff().abs().fillna(pos.abs())
    return pos * df["ret1"].shift(-lag if lag_fixed else lag) - 2e-4 * turn


def v2_run(df, lags, lag_fixed=False, causal_vol=False) -> Dict:
    tr, te = df.loc[: C.TRAIN_END], df.loc[C.TEST_START:]
    grid = []
    for short_ok in (False, True):
        for lag in lags:
            for th in (0.5, 1.0, 1.5, 2.0):
                grid.append({"short": short_ok, "th": th, "lag": lag,
                             **_stats(v2_returns(tr, th, short_ok, lag, lag_fixed, causal_vol))})
    g = pd.DataFrame(grid).sort_values(["sharpe", "total_return"], ascending=False)
    best = g.iloc[0]
    test = _stats(v2_returns(te, best.th, bool(best.short), int(best.lag), lag_fixed, causal_vol))
    kind = "long/short" if best.short else "long-only"
    return {"selected": f"{kind}, |z|>{best.th:g}, lag {int(best.lag)}", "train_sharpe": best.sharpe,
            "train_return": best.total_return, "test_sharpe": test["sharpe"],
            "test_return": test["total_return"], "test_max_dd": test["max_drawdown"], "grid": g}


# --------------------------------------------------------------------------- audit tables
def reproduce_saved_outputs(df: pd.DataFrame) -> pd.DataFrame:
    """Rerun the originals and compare with the files they wrote in 2025."""
    out = C.ROOT / "legacy" / "outputs"
    rows = []
    v1 = v1_run(df, range(6))
    saved1 = pd.read_csv(out / "v1_grid_train.csv").iloc[0]
    rows.append(("v1", "best train Sharpe", saved1["sharpe"], v1["train_sharpe"]))
    v2 = v2_run(df, range(3))
    saved2 = pd.read_csv(out / "v2_grid_train.csv").iloc[0]
    rows.append(("v2", "best train Sharpe", saved2["sharpe"], v2["train_sharpe"]))
    for ver, res in [("v1", v1), ("v2", v2)]:
        eq = pd.read_csv(out / f"{ver}_equity_curve.csv", parse_dates=["DateTime"], index_col="DateTime")
        test_eq = eq.loc[C.TEST_START:, "Strategy"]
        rows.append((ver, "test total return (from saved equity curve)", test_eq.iloc[-1] / test_eq.iloc[0] - 1,
                     res["test_return"]))
        jump = eq.loc[C.TEST_START:, "Strategy"].iloc[0] / eq.loc[: C.TRAIN_END, "Strategy"].iloc[-1] - 1
        rows.append((ver, "artificial equity jump at 2022-01-03 in saved chart", jump, np.nan))
    return pd.DataFrame(rows, columns=["version", "quantity", "saved_original", "reproduced"])


def ablation(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the fixes cumulatively so each row isolates the effect of one change."""
    steps: List[tuple] = [
        ("v1", "0. as written", v1_run(df, range(6))),
        ("v1", "1. lag direction fixed", v1_run(df, range(6), lag_fixed=True)),
        ("v1", "2. + costs on turnover, not every day held", v1_run(df, range(6), True, True)),
        ("v1", "3. + lag >= 1 (causal execution)", v1_run(df, range(1, 6), True, True)),
        ("v2", "0. as written", v2_run(df, range(3))),
        ("v2", "1. volatility estimate excludes the traded return", v2_run(df, range(3), causal_vol=True)),
        ("v2", "2. + lag direction fixed", v2_run(df, range(3), lag_fixed=True, causal_vol=True)),
        ("v2", "3. + lag >= 1 (causal execution)", v2_run(df, range(1, 4), lag_fixed=True, causal_vol=True)),
    ]
    cols = ["selected", "train_sharpe", "train_return", "test_sharpe", "test_return", "test_max_dd"]
    return pd.DataFrame([{"version": v, "step": s, **{c: r[c] for c in cols}} for v, s, r in steps])


def lag_bug_by_lag(df: pd.DataFrame) -> pd.DataFrame:
    """Mean train Sharpe across thresholds, per lag, with the original vs corrected return alignment."""
    tr = df.loc[: C.TRAIN_END]
    rows = []
    for lag in range(6):
        for th in (0.5, 1.0, 1.5, 2.0):
            rows.append({"lag": lag, "th": th,
                         "as_written": _stats(v1_returns(tr, th, lag))["sharpe"],
                         "corrected": _stats(v1_returns(tr, th, lag, lag_fixed=True))["sharpe"]})
    return pd.DataFrame(rows)

