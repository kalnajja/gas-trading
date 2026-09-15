import numpy as np
import pandas as pd
import pytest

from conftest import synthetic_panel
from gasweather import config as C
from gasweather.data import daily_temperature, hdd_features, make_panel
from gasweather.metrics import (deflated_sharpe, drawdown, expected_max_sharpe, probabilistic_sharpe, sharpe,
                                stationary_bootstrap_sharpe, summarize)
from gasweather.validation import config_grid, walk_forward


def _hourly(days: int, temp: float = 5.0) -> pd.DataFrame:
    ts = pd.date_range("2020-01-01", periods=24 * days, freq="h")
    return pd.DataFrame({"DateTime": ts, C.TEMP_COL: temp})


def test_days_with_too_few_readings_become_missing():
    h = _hourly(2)
    h.loc[h.index[24:24 + 7], C.TEMP_COL] = np.nan  # day 2 keeps 17 readings
    daily = daily_temperature(h)
    assert daily.iloc[0] == pytest.approx(5.0)
    assert np.isnan(daily.iloc[1])


def test_hdd_is_floored_at_zero_and_zscore_is_trailing():
    rng = np.random.default_rng(0)
    temps = pd.Series(rng.normal(8, 6, 120), index=pd.date_range("2020-01-01", periods=120, freq="D"))
    f = hdd_features(temps)
    assert (f["hdd"] >= 0).all()
    tampered = temps.copy()
    tampered.iloc[81:] = -40.0
    pd.testing.assert_series_equal(f["hdd_z"].iloc[:81], hdd_features(tampered)["hdd_z"].iloc[:81])


def test_panel_returns_are_backward_looking_and_stop_with_the_weather():
    hourly = _hourly(60)
    close = pd.Series(np.linspace(3, 4, 80), index=pd.bdate_range("2019-12-25", periods=80))
    p = make_panel(hourly, close)
    assert p.index.max() <= hourly["DateTime"].max()
    assert p.index.min() >= hourly["DateTime"].min().normalize()
    t = p.index[10]
    prev = close.index[close.index.get_loc(t) - 1]
    assert p.loc[t, "ret"] == pytest.approx(close[t] / close[prev] - 1)


def test_basic_metrics():
    r = pd.Series([0.10, -0.50, 1.00], index=pd.bdate_range("2020-01-01", periods=3))
    assert drawdown(r).min() == pytest.approx(-0.50)
    s = summarize(r)
    assert s["total_return"] == pytest.approx(1.1 * 0.5 * 2.0 - 1)
    x = pd.Series(np.tile([0.01, -0.005], 200))
    assert sharpe(x) == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252))


def test_exposure_and_entries():
    idx = pd.bdate_range("2020-01-01", periods=8)
    held = pd.Series([0, 1, 1, 0, -1, -1, 1, 0], index=idx, dtype=float)
    s = summarize(pd.Series(0.001, index=idx), held)
    assert s["exposure"] == pytest.approx(5 / 8)
    assert s["entries"] == 3  # enter long, enter short, flip to long


def test_probabilistic_sharpe_is_one_half_for_a_zero_mean_series():
    x = pd.Series(np.tile([0.01, -0.01], 300))
    assert probabilistic_sharpe(x) == pytest.approx(0.5)


def test_more_trials_raise_the_luck_hurdle():
    rng = np.random.default_rng(0)
    few, many = rng.normal(0, 0.02, 5), rng.normal(0, 0.02, 500)
    many = many / many.std(ddof=1) * few.std(ddof=1)
    assert expected_max_sharpe(many) > expected_max_sharpe(few)
    r = pd.Series(rng.normal(0.0005, 0.01, 1500))
    assert deflated_sharpe(r, many)["deflated_sharpe_prob"] < probabilistic_sharpe(r)


def test_bootstrap_is_reproducible():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 300))
    a, b = stationary_bootstrap_sharpe(r, n_boot=200), stationary_bootstrap_sharpe(r, n_boot=200)
    assert a.shape == (200,) and np.array_equal(a, b)


def test_grid_is_causal_and_complete():
    grid = config_grid()
    assert len(grid) == 24 and min(c.lag for c in grid) == 1


def test_walk_forward_choices_only_depend_on_the_past():
    p = synthetic_panel(n=1600, seed=3, start="2015-01-01")
    configs = config_grid()
    _, picks = walk_forward(p, configs, first_year=2017)
    tampered = p.copy()
    late = tampered.index >= "2019-01-01"
    tampered.loc[late, "ret"] = -tampered.loc[late, "ret"]
    tampered.loc[late, "hdd_z"] = -tampered.loc[late, "hdd_z"]
    _, picks2 = walk_forward(tampered, configs, first_year=2017)
    early = picks["year"] <= 2019
    pd.testing.assert_frame_equal(picks.loc[early, ["year", "selected", "history_sharpe"]],
                                  picks2.loc[early, ["year", "selected", "history_sharpe"]])
