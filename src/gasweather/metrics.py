"""Performance and statistical-significance measures. No scipy dependency."""
from __future__ import annotations

from statistics import NormalDist
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .config import TRADING_DAYS

_N = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def equity(r: pd.Series) -> pd.Series:
    return (1.0 + r.fillna(0.0)).cumprod()


def sharpe(r: pd.Series) -> float:
    """Annualised Sharpe of daily returns. Futures P&L is already an excess return."""
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if len(r) > 1 and sd > 0 else float("nan")


def drawdown(r: pd.Series) -> pd.Series:
    eq = equity(r)
    return eq / eq.cummax() - 1.0


def summarize(r: pd.Series, held: Optional[pd.Series] = None) -> Dict[str, float]:
    r = r.dropna()
    n = len(r)
    years = n / TRADING_DAYS
    growth = float(equity(r).iloc[-1]) if n else float("nan")
    out = {
        "start": str(r.index.min().date()) if n else "",
        "end": str(r.index.max().date()) if n else "",
        "days": n,
        "total_return": growth - 1.0,
        "cagr": growth ** (1.0 / years) - 1.0 if n else float("nan"),
        "ann_vol": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if n > 1 else float("nan"),
        "sharpe": sharpe(r),
        "max_drawdown": float(drawdown(r).min()) if n else float("nan"),
    }
    if held is not None:
        h = held.reindex(r.index).fillna(0.0)
        active = h != 0
        prev_sign = np.sign(h.shift(1).fillna(0.0))
        out["exposure"] = float(active.mean())
        out["entries"] = int((active & (np.sign(h) != prev_sign)).sum())
        out["hit_rate"] = float((r[active] > 0).mean()) if active.any() else float("nan")
    return out


def _sharpe_se_denominator(r: pd.Series, sr_daily: float) -> float:
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas reports excess kurtosis
    return float(np.sqrt(max(1e-12, 1.0 - skew * sr_daily + (kurt - 1.0) / 4.0 * sr_daily ** 2)))


def probabilistic_sharpe(r: pd.Series, benchmark_sr_daily: float = 0.0) -> float:
    """P(true Sharpe > benchmark) accounting for sample length, skew and fat tails (Bailey & López de Prado, 2012)."""
    r = r.dropna()
    sr = r.mean() / r.std(ddof=1)
    z = (sr - benchmark_sr_daily) * np.sqrt(len(r) - 1) / _sharpe_se_denominator(r, sr)
    return float(_N.cdf(z))


def expected_max_sharpe(trial_sharpes_daily: Sequence[float]) -> float:
    """Expected best daily Sharpe among N skill-less trials with the observed cross-trial variance."""
    s = np.asarray([x for x in trial_sharpes_daily if np.isfinite(x)])
    n = len(s)
    return float(
        np.sqrt(s.var(ddof=1))
        * ((1 - _EULER_GAMMA) * _N.inv_cdf(1 - 1.0 / n) + _EULER_GAMMA * _N.inv_cdf(1 - 1.0 / (n * np.e)))
    )


def deflated_sharpe(r_selected: pd.Series, trial_sharpes_daily: Sequence[float]) -> Dict[str, float]:
    """Deflated Sharpe ratio (Bailey & López de Prado, 2014): PSR against the best-of-N-by-luck hurdle."""
    hurdle = expected_max_sharpe(trial_sharpes_daily)
    return {
        "n_trials": len(trial_sharpes_daily),
        "hurdle_sharpe_annual": hurdle * np.sqrt(TRADING_DAYS),
        "deflated_sharpe_prob": probabilistic_sharpe(r_selected, hurdle),
    }


def stationary_bootstrap_sharpe(
    r: pd.Series, n_boot: int = 5000, mean_block: int = 10, seed: int = 7
) -> np.ndarray:
    """Sharpe ratios of stationary-bootstrap resamples (Politis & Romano, 1994); keeps short-range dependence."""
    x = r.dropna().to_numpy()
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, n_boot)
    new_block = rng.random((n_boot, n)) < 1.0 / mean_block
    jumps = rng.integers(0, n, (n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], jumps[:, t], (idx[:, t - 1] + 1) % n)
    samples = x[idx]
    sd = samples.std(axis=1, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, samples.mean(axis=1) / sd * np.sqrt(TRADING_DAYS), 0.0)


def spearman(a: pd.Series, b: pd.Series) -> float:
    df = pd.concat([a, b], axis=1).dropna()
    return float(df.iloc[:, 0].rank().corr(df.iloc[:, 1].rank()))
