"""The properties that the original v1/v2 code violated. If any of these fail, results are not trustworthy."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_panel
from gasweather.backtest import pnl_from_positions, run_backtest, target_positions
from gasweather.config import StrategyConfig
from gasweather.legacy import v1_returns
from gasweather.metrics import sharpe

ALL_MONTHS = tuple(range(1, 13))


@pytest.mark.parametrize("lag", [1, 2, 3])
@pytest.mark.parametrize("long_short", [False, True])
def test_positions_ignore_everything_after_the_decision_date(panel, lag, long_short):
    cfg = StrategyConfig(z_threshold=0.5, long_short=long_short, lag=lag, heating_months=ALL_MONTHS)
    cut = panel.index[400]
    tampered = panel.copy()
    future = tampered.index > cut
    tampered.loc[future, "ret"] = tampered.loc[future, "ret"] * -5 + 0.3
    tampered.loc[future, "hdd_z"] = 99.0
    pd.testing.assert_series_equal(target_positions(panel, cfg).loc[:cut], target_positions(tampered, cfg).loc[:cut])


def test_pnl_is_paid_by_the_return_after_the_position_was_set(panel):
    cfg = StrategyConfig(z_threshold=0.5, heating_months=ALL_MONTHS)
    pos = target_positions(panel, cfg)
    bt = run_backtest(panel, cfg)
    np.testing.assert_allclose(bt["held"].iloc[1:].to_numpy(), pos.iloc[:-1].to_numpy())
    np.testing.assert_allclose(bt["gross"], bt["held"] * panel["ret"])


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_a_single_cold_day_trades_exactly_lag_days_later(panel, lag):
    quiet = panel.assign(hdd_z=0.0)
    s = 100
    quiet.iloc[s, quiet.columns.get_loc("hdd_z")] = 3.0
    cfg = StrategyConfig(z_threshold=2.0, lag=lag, heating_months=ALL_MONTHS)
    pos = target_positions(quiet, cfg)
    assert list(np.flatnonzero(pos.to_numpy())) == [s + lag]
    bt = run_backtest(quiet, cfg)
    assert list(np.flatnonzero(bt["held"].to_numpy())) == [s + lag + 1]


def test_volatility_scaling_uses_only_known_returns(panel):
    cfg = StrategyConfig(z_threshold=-10.0, long_short=False, heating_months=ALL_MONTHS)  # always long
    t = 300
    shocked = panel.copy()
    shocked.iloc[t + 1, shocked.columns.get_loc("ret")] = 0.9
    assert target_positions(panel, cfg).iloc[t] == target_positions(shocked, cfg).iloc[t]


def test_same_day_execution_is_rejected():
    with pytest.raises(ValueError):
        StrategyConfig(lag=0)


def test_engine_cannot_profit_from_a_world_where_returns_follow_future_weather():
    """Returns are +1% when the weather two days AHEAD is cold (and zero-mean overall). Only look-ahead can exploit it.

    The original v1 alignment, `signal * ret1.shift(lag)`, harvests it perfectly; the engine finds nothing.
    """
    p = synthetic_panel(n=3000, seed=4)
    lead = 3
    future_cold = (p["hdd_z"].shift(-(lead - 1)) > 1.0).astype(float)
    down = -0.01 * future_cold.mean() / (1 - future_cold.mean())
    p["ret"] = np.where(future_cold == 1, 0.01, down) + np.random.default_rng(1).normal(0, 0.005, len(p))
    p = p.iloc[: -lead]
    p["close"] = 3.0 * (1 + p["ret"]).cumprod()

    legacy_df = pd.DataFrame({"z": p["hdd_z"], "ret1": p["ret"].shift(-1)})
    assert sharpe(v1_returns(legacy_df, th=1.0, lag=lead)) > 3

    for lag in (1, 2, 3):
        cfg = StrategyConfig(z_threshold=1.0, long_short=False, lag=lag, heating_months=ALL_MONTHS, cost_bps=0.0)
        assert abs(sharpe(run_backtest(p, cfg)["net"])) < 1.0


def test_costs_are_charged_on_turnover_not_on_holding(panel):
    idx = panel.index[:6]
    sub = panel.loc[idx].assign(ret=0.0)
    pos = pd.Series([0.0, 1.0, 1.0, 1.0, 0.0, 0.0], index=idx)
    bt = pnl_from_positions(sub, pos, cost_bps=10.0)
    np.testing.assert_allclose(bt["cost"].to_numpy(), [0, 0, 1e-3, 0, 0, 1e-3])


def test_heating_season_filter_blocks_summer_signals(panel):
    summer = panel[panel.index.month.isin([6, 7, 8])].assign(hdd_z=5.0)
    cfg = replace(StrategyConfig(), z_threshold=1.0)
    assert (target_positions(summer, cfg) == 0).all()
