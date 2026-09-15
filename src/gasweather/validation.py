"""Parameter search, holdout, walk-forward, and the diagnostics that test whether any edge is real."""
from __future__ import annotations

from dataclasses import asdict, replace
from itertools import product
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from . import config as C
from .backtest import pnl_from_positions, run_backtest, target_positions
from .config import StrategyConfig
from .metrics import sharpe, spearman, summarize


def config_grid(base: StrategyConfig = StrategyConfig(), grid: Dict[str, tuple] = C.GRID) -> List[StrategyConfig]:
    keys = list(grid)
    return [replace(base, **dict(zip(keys, values))) for values in product(*(grid[k] for k in keys))]


def grid_search(panel: pd.DataFrame, configs: List[StrategyConfig]) -> pd.DataFrame:
    """Train metrics drive selection. Test metrics are recorded only to measure overfitting afterwards."""
    rows = []
    for cfg in configs:
        bt = run_backtest(panel, cfg)
        tr, te = bt.loc[: C.TRAIN_END], bt.loc[C.TEST_START:]
        s_tr, s_te = summarize(tr["net"], tr["held"]), summarize(te["net"], te["held"])
        rows.append({
            "long_short": cfg.long_short, "z_threshold": cfg.z_threshold, "lag": cfg.lag, "label": cfg.label,
            "train_sharpe": s_tr["sharpe"], "train_return": s_tr["total_return"],
            "train_max_dd": s_tr["max_drawdown"], "train_exposure": s_tr["exposure"],
            "test_sharpe": s_te["sharpe"], "test_return": s_te["total_return"],
            "test_max_dd": s_te["max_drawdown"],
        })
    return pd.DataFrame(rows)


def select(grid: pd.DataFrame, base: StrategyConfig = StrategyConfig(), sharpe_col: str = "train_sharpe",
           return_col: str = "train_return") -> StrategyConfig:
    """Same rule as v1/v2: highest Sharpe, ties broken by total return."""
    best = grid.sort_values([sharpe_col, return_col], ascending=False).iloc[0]
    return replace(base, long_short=bool(best["long_short"]), z_threshold=float(best["z_threshold"]),
                   lag=int(best["lag"]))


def performance_table(bt: pd.DataFrame) -> pd.DataFrame:
    """Strategy vs buy-and-hold vs buy-and-hold scaled to the strategy's realised volatility, per period."""
    rows = []
    for period, sl in [("train", bt.loc[: C.TRAIN_END]), ("test", bt.loc[C.TEST_START:])]:
        strat = summarize(sl["net"], sl["held"])
        k = strat["ann_vol"] / summarize(sl["market"])["ann_vol"]
        for name, s in [("strategy", strat), ("buy_and_hold", summarize(sl["market"])),
                        ("buy_and_hold_vol_matched", summarize(sl["market"] * k))]:
            rows.append({"period": period, "series": name, **s})
    return pd.DataFrame(rows)


def cost_sensitivity(panel: pd.DataFrame, cfg: StrategyConfig, bps=(0, 2, 5, 10, 20)) -> pd.DataFrame:
    rows = []
    for b in bps:
        te = run_backtest(panel, replace(cfg, cost_bps=float(b))).loc[C.TEST_START:]
        s = summarize(te["net"])
        rows.append({"cost_bps": b, "test_sharpe": s["sharpe"], "test_return": s["total_return"],
                     "test_max_dd": s["max_drawdown"]})
    return pd.DataFrame(rows)


def walk_forward(panel: pd.DataFrame, configs: List[StrategyConfig],
                 first_year: int = C.WALK_FORWARD_FIRST_YEAR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Each January, re-select parameters on all returns realised before that year, trade the year."""
    bts = {cfg: run_backtest(panel, cfg) for cfg in configs}
    last_year = panel.index.max().year
    pieces, picks = [], []
    for year in range(first_year, last_year + 1):
        hist_end, y0, y1 = f"{year - 1}-12-31", f"{year}-01-01", f"{year}-12-31"
        scores = [(sharpe(bt.loc[:hist_end, "net"]), float((1 + bt.loc[:hist_end, "net"]).prod()), cfg)
                  for cfg, bt in bts.items()]
        tr_sharpe, _, best = max(scores, key=lambda x: (x[0], x[1]))
        pos = target_positions(panel, best).loc[y0:y1]
        pieces.append(pos)
        yr = pnl_from_positions(panel, pos, best.cost_bps).loc[y0:y1]
        picks.append({"year": year, "selected": best.label, "long_short": best.long_short,
                      "z_threshold": best.z_threshold, "lag": best.lag, "history_sharpe": tr_sharpe,
                      "oos_return": summarize(yr["net"])["total_return"], "oos_sharpe": summarize(yr["net"])["sharpe"],
                      "market_return": summarize(yr["market"])["total_return"]})
    # Stitch positions first so switching parameters between years pays its turnover.
    stitched = pnl_from_positions(panel, pd.concat(pieces), configs[0].cost_bps).loc[f"{first_year}-01-01":]
    return stitched, pd.DataFrame(picks)


def placebo_shift_test(panel: pd.DataFrame, cfg: StrategyConfig, n: int = 1000, min_shift: int = 60,
                       seed: int = 11) -> Dict[str, float]:
    """Circularly shift the weather series against prices. Keeps the signal's frequency, persistence and
    seasonality but breaks any genuine link to the market. Reports where the real test Sharpe ranks."""
    actual = sharpe(run_backtest(panel, cfg).loc[C.TEST_START:, "net"])
    rng = np.random.default_rng(seed)
    z = panel["hdd_z"].to_numpy()
    shifts = rng.integers(min_shift, len(z) - min_shift, n)
    out = np.empty(n)
    for i, k in enumerate(shifts):
        shifted = panel.assign(hdd_z=np.roll(z, k))
        out[i] = sharpe(run_backtest(shifted, cfg).loc[C.TEST_START:, "net"])
    return {"actual_test_sharpe": actual, "placebo_median": float(np.nanmedian(out)),
            "placebo_p95": float(np.nanpercentile(out, 95)),
            "p_value": float((np.sum(out >= actual) + 1) / (np.sum(np.isfinite(out)) + 1)), "n": n}


def signal_diagnostics(panel: pd.DataFrame, heating_months=StrategyConfig().heating_months,
                       horizons=(1, 5, 10)) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Model-free check: does today's HDD z-score rank-correlate with NG returns starting tomorrow?

    Forward windows start at t+1 (the first return a lag-1 position can earn). Heating season only.
    """
    close = panel["close"]
    season = panel.index.month.isin(heating_months)
    ic_rows = []
    for h in horizons:
        fwd = (close.shift(-(h + 1)) / close.shift(-1) - 1.0).rename("fwd")
        df = pd.concat([panel["hdd_z"], fwd], axis=1)[season].dropna()
        for period, sl in [("train", df.loc[: C.TRAIN_END]), ("test", df.loc[C.TEST_START:]), ("all", df)]:
            ic = spearman(sl["hdd_z"], sl["fwd"])
            ic_rows.append({"horizon_days": h, "period": period, "n": len(sl), "spearman_ic": ic,
                            # overlapping windows inflate naive t-stats for h > 1; report h = 1 only
                            "t_stat": ic * np.sqrt((len(sl) - 2) / (1 - ic ** 2)) if h == 1 else np.nan})
    nxt = panel["ret"].shift(-2).rename("next_ret")  # return realised by a lag-1 position
    df = pd.concat([panel["hdd_z"], nxt], axis=1)[season].dropna()
    edges = [-np.inf, -2, -1, 0, 1, 2, np.inf]
    labels = ["z ≤ −2", "−2 < z ≤ −1", "−1 < z ≤ 0", "0 < z ≤ 1", "1 < z ≤ 2", "z > 2"]
    bucket_rows = []
    for period, sl in [("train", df.loc[: C.TRAIN_END]), ("test", df.loc[C.TEST_START:])]:
        g = sl.groupby(pd.cut(sl["hdd_z"], edges, labels=labels), observed=False)["next_ret"]
        for lab, grp in g:
            m, s, k = grp.mean(), grp.std(ddof=1), len(grp)
            bucket_rows.append({"period": period, "bucket": lab, "n": k, "mean_bps": m * 1e4,
                                "ci95_bps": 1.96 * s / np.sqrt(k) * 1e4 if k > 1 else np.nan})
    return pd.DataFrame(ic_rows), pd.DataFrame(bucket_rows)


def config_dict(cfg: StrategyConfig) -> dict:
    d = asdict(cfg)
    d["heating_months"] = list(d["heating_months"])
    d["label"] = cfg.label
    return d
