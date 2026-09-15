"""End-to-end research run: every table, figure and number quoted in the README comes from here."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from . import legacy, plots
from .backtest import run_backtest
from .data import data_quality, load_hourly_weather, load_panel
from .metrics import deflated_sharpe, probabilistic_sharpe, sharpe, spearman, stationary_bootstrap_sharpe, summarize
from .validation import (config_dict, config_grid, cost_sensitivity, grid_search, performance_table,
                         placebo_shift_test, select, signal_diagnostics, walk_forward)


def _write(df: pd.DataFrame, name: str) -> None:
    C.TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TABLES / name, index=False, float_format="%.6g")


def _log(msg: str) -> None:
    print(f"[gasweather] {msg}", flush=True)


def run() -> dict:
    _log("loading data")
    panel = load_panel()
    _write(data_quality(load_hourly_weather(), panel), "data_quality.csv")

    _log("grid search on the training period (24 configurations)")
    configs = config_grid()
    grid = grid_search(panel, configs)
    _write(grid.sort_values("train_sharpe", ascending=False), "grid_search.csv")
    cfg = select(grid)
    rho = spearman(grid["train_sharpe"], grid["test_sharpe"])

    _log(f"selected: {cfg.label}; evaluating the 2022+ holdout")
    bt = run_backtest(panel, cfg)
    perf = performance_table(bt)
    _write(perf, "holdout_performance.csv")
    bt.assign(position_decided=bt["held"].shift(-1)).to_csv(C.TABLES / "holdout_daily_pnl.csv", float_format="%.6g")
    costs = cost_sensitivity(panel, cfg)
    _write(costs, "cost_sensitivity.csv")

    _log("significance: PSR, deflated Sharpe, stationary bootstrap, placebo")
    train, test = bt.loc[: C.TRAIN_END], bt.loc[C.TEST_START:]
    trial_daily = [(sharpe(run_backtest(panel, c).loc[: C.TRAIN_END, "net"]) / np.sqrt(C.TRADING_DAYS))
                   for c in configs]
    dsr = deflated_sharpe(train["net"], trial_daily)
    boot = stationary_bootstrap_sharpe(test["net"])
    placebo = placebo_shift_test(panel, cfg)

    _log("walk-forward")
    wf, picks = walk_forward(panel, configs)
    _write(picks, "walk_forward_by_year.csv")
    wf_k = wf["net"].std() / wf["market"].std()
    wf_boot = stationary_bootstrap_sharpe(wf["net"])
    top_days = wf["net"].nlargest(10)
    top_days.rename("net_return").to_frame().to_csv(C.TABLES / "walk_forward_top_days.csv", float_format="%.6g")

    _log("signal diagnostics")
    ic, buckets = signal_diagnostics(panel)
    _write(ic, "signal_ic.csv")
    _write(buckets, "signal_buckets.csv")

    _log("legacy audit: reproduce v1/v2 and apply fixes one at a time")
    ldf = legacy.legacy_frame()
    repro = legacy.reproduce_saved_outputs(ldf)
    abl = legacy.ablation(ldf)
    lag_tbl = legacy.lag_bug_by_lag(ldf)
    _write(repro, "legacy_reproduction.csv")
    _write(abl, "legacy_ablation.csv")
    _write(lag_tbl, "legacy_lag_bug.csv")
    v1c = abl[(abl.version == "v1") & (abl.step.str.startswith("3."))].iloc[0]
    v1_placebo = legacy_v1_placebo(ldf, v1c["selected"])

    _log("figures")
    plots.equity_and_drawdown(bt, cfg.label)
    plots.lookahead_bug(lag_tbl)
    plots.train_vs_test(grid, cfg.label, rho)
    plots.signal_buckets(buckets)
    plots.walk_forward_years(picks)
    plots.bootstrap_hist(boot, float(summarize(test["net"])["sharpe"]), placebo)

    test_rows = perf[perf.period == "test"].set_index("series")
    metrics = {
        "selected_config": config_dict(cfg),
        "holdout": {p: perf[perf.period == p].set_index("series").drop(columns="period").to_dict("index")
                    for p in ("train", "test")},
        "significance": {
            "train_probabilistic_sharpe": probabilistic_sharpe(train["net"]),
            "train_deflated_sharpe": dsr,
            "test_probabilistic_sharpe": probabilistic_sharpe(test["net"]),
            "test_bootstrap_sharpe_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "test_bootstrap_p_sharpe_le_0": float((boot <= 0).mean()),
            "test_placebo": placebo,
            "grid_train_test_sharpe_rank_corr": rho,
        },
        "walk_forward": {"strategy": summarize(wf["net"], wf["held"]), "buy_and_hold": summarize(wf["market"]),
                         "buy_and_hold_vol_matched": summarize(wf["market"] * wf_k),
                         "probabilistic_sharpe": probabilistic_sharpe(wf["net"]),
                         "bootstrap_sharpe_ci95": [float(np.percentile(wf_boot, 2.5)), float(np.percentile(wf_boot, 97.5))],
                         "total_return_ex_best_5_days": float((1 + wf["net"].drop(top_days.index[:5])).prod() - 1),
                         "total_return_ex_best_10_days": float((1 + wf["net"].drop(top_days.index)).prod() - 1),
                         "return_by_subperiod": {
                             "2018-2021": summarize(wf.loc[:C.TRAIN_END, "net"])["total_return"],
                             "2022-2025": summarize(wf.loc[C.TEST_START:, "net"])["total_return"]}},
        "cost_sensitivity": costs.to_dict("records"),
        "legacy": {"reproduction": repro.to_dict("records"), "ablation": abl.to_dict("records"),
                   "v1_corrected_placebo": v1_placebo},
        "data": {"panel_start": str(panel.index.min().date()), "panel_end": str(panel.index.max().date()),
                 "test_days": int(len(test))},
    }
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))
    _log(f"done. strategy test Sharpe {test_rows.loc['strategy', 'sharpe']:.2f}, "
         f"return {test_rows.loc['strategy', 'total_return']:.2%}; results/ updated")
    return metrics


def legacy_v1_placebo(ldf: pd.DataFrame, selected: str, n: int = 1000, seed: int = 11) -> dict:
    """Is the corrected v1 test result distinguishable from a weather series with no link to prices?"""
    th = float(selected.split("z>")[1].split(",")[0])
    lag = int(selected.rsplit("lag ", 1)[1])
    te_slice = slice(C.TEST_START, None)
    actual = sharpe(legacy.v1_returns(ldf.loc[te_slice], th, lag, True, True))
    rng = np.random.default_rng(seed)
    z = ldf["z"].to_numpy()
    out = np.array([sharpe(legacy.v1_returns(ldf.assign(z=np.roll(z, k)).loc[te_slice], th, lag, True, True))
                    for k in rng.integers(60, len(z) - 60, n)])
    return {"config": selected, "actual_test_sharpe": actual, "placebo_median": float(np.median(out)),
            "p_value": float((np.sum(out >= actual) + 1) / (n + 1)), "n": n}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)

