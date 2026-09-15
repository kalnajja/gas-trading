"""Figures for the README. One visual system: blue = strategy, orange = benchmark / original code."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

from . import config as C  # noqa: E402
from .metrics import drawdown, equity  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
TRAIN_SHADE = "#f0efec"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": AXIS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "lines.linewidth": 1.5,
    "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
})


def _save(fig, name: str) -> Path:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _shade_train(ax, start, end):
    ax.axvspan(start, pd.Timestamp(C.TRAIN_END), color=TRAIN_SHADE, zorder=0, lw=0)
    ax.axvline(pd.Timestamp(C.TEST_START), color=AXIS, lw=1, zorder=1)


def equity_and_drawdown(bt: pd.DataFrame, label: str) -> Path:
    """Growth of $1 for the strategy and for NG=F scaled to the same realised volatility."""
    k = bt["net"].std() / bt["market"].std()
    strat, bench = bt["net"], bt["market"] * k
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for ax in (ax1, ax2):
        _shade_train(ax, bt.index.min(), bt.index.max())
    ax1.plot(equity(bench), color=ORANGE, lw=1.3, label=f"Buy & hold NG=F, scaled to the same volatility (×{k:.3f})")
    ax1.plot(equity(strat), color=BLUE, lw=1.8, label=f"Strategy: {label}")
    ax1.axhline(1, color=AXIS, lw=0.8, zorder=1)
    ax1.set_ylabel("Growth of $1")
    ax1.set_title("Selected strategy vs a risk-matched buy & hold")
    ax1.legend(loc="upper left")
    tf = ax1.get_xaxis_transform()
    ax1.text(pd.Timestamp("2015-03-01"), 0.03, "TRAIN 2015–2021 · parameters chosen here", transform=tf, color=MUTED, fontsize=8)
    ax1.text(pd.Timestamp("2022-02-15"), 0.03, "TEST 2022–2025 · out of sample", transform=tf, color=MUTED, fontsize=8)
    ax2.fill_between(drawdown(bench).index, drawdown(bench), 0, color=ORANGE, alpha=0.18, lw=0)
    ax2.plot(drawdown(bench), color=ORANGE, lw=1)
    ax2.plot(drawdown(strat), color=BLUE, lw=1.5)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax2.set_ylabel("Drawdown")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, "equity_curve.png")


def lookahead_bug(lag_table: pd.DataFrame) -> Path:
    """Mean train Sharpe by lag, original alignment vs corrected."""
    g = lag_table.groupby("lag")[["as_written", "corrected"]].mean()
    x = np.arange(len(g))
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 3.8))
    b1 = ax.bar(x - w / 2 - 0.01, g["as_written"], w, color=ORANGE, label="As written: ret1.shift(+lag)  — pays a past return")
    b2 = ax.bar(x + w / 2 + 0.01, g["corrected"], w, color=BLUE, label="Corrected: return realised after the signal")
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + (0.02 if h >= 0 else -0.02), f"{h:.2f}",
                    ha="center", va="bottom" if h >= 0 else "top", fontsize=8, color=INK_2)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_ylim(min(-0.12, g.min().min() - 0.1), g.max().max() + 0.12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"lag {i}" for i in g.index])
    ax.set_ylabel("Mean train Sharpe (4 thresholds)")
    ax.set_title("v1's lag bug: the longest lags looked best because they peeked at the future")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    return _save(fig, "lookahead_bug.png")


def train_vs_test(grid: pd.DataFrame, selected_label: str, rho: float) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for ls, color, name in [(False, BLUE, "long-only"), (True, AQUA, "long/short")]:
        sub = grid[grid["long_short"] == ls]
        ax.scatter(sub["train_sharpe"], sub["test_sharpe"], s=46, color=color, edgecolor=SURFACE, lw=1.5,
                   label=name, zorder=3)
    sel = grid[grid["label"] == selected_label].iloc[0]
    ax.scatter([sel["train_sharpe"]], [sel["test_sharpe"]], s=170, facecolor="none", edgecolor=INK, lw=1.3, zorder=4)
    ax.annotate(f"selected: {selected_label}\nbest train Sharpe {sel['train_sharpe']:.2f} → test {sel['test_sharpe']:.2f}",
                (sel["train_sharpe"], sel["test_sharpe"]), xytext=(sel["train_sharpe"] - 0.05, -0.62), ha="right",
                fontsize=8, color=INK_2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    x0, x1 = grid["train_sharpe"].min() - 0.15, grid["train_sharpe"].max() + 0.12
    y0, y1 = grid["test_sharpe"].min() - 0.12, max(grid["test_sharpe"].max() + 0.15, 0.5)
    d0, d1 = max(x0, y0), min(x1, y1)
    ax.plot([d0, d1], [d0, d1], color=AXIS, lw=0.9, ls="--", zorder=1)
    ax.text(0.3, 0.3, " test = train", rotation=35, rotation_mode="anchor", ha="left", va="bottom",
            fontsize=8, color=MUTED, transform_rotates_text=True)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("Train Sharpe (2015–2021)")
    ax.set_ylabel("Test Sharpe (2022–2025)")
    ax.set_title(f"All 24 configurations: train Sharpe barely predicts test Sharpe (rank ρ = {rho:+.2f})")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper left")
    return _save(fig, "train_vs_test.png")


def signal_buckets(buckets: pd.DataFrame) -> Path:
    labels = list(dict.fromkeys(buckets["bucket"]))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    for off, period, color, name in [(-0.17, "train", BLUE, "Train 2015–2021"), (0.17, "test", ORANGE, "Test 2022–2025")]:
        sub = buckets[buckets["period"] == period].set_index("bucket").loc[labels]
        ax.errorbar(x + off, sub["mean_bps"], yerr=sub["ci95_bps"], fmt="o", ms=6, color=color,
                    ecolor=color, elinewidth=1.2, capsize=0, label=name, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 70)
    counts = buckets.groupby("bucket", observed=False)["n"].sum()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lab}\nn = {int(counts[lab])}" for lab in labels])
    ax.set_xlabel("HDD z-score on the weather day (heating season)")
    ax.set_ylabel("Next tradable NG=F return (bps)")
    ax.set_title("The z > 2 premium seen in training disappears in the test period (bars = 95% CI)")
    ax.title.set_fontsize(10)
    ax.legend(loc="upper center", ncol=2)
    ax.grid(axis="x", visible=False)
    return _save(fig, "signal_buckets.png")


def walk_forward_years(picks: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    x = np.arange(len(picks))
    colors = [BLUE if v >= 0 else ORANGE for v in picks["oos_return"]]
    bars = ax.bar(x, picks["oos_return"], 0.6, color=colors)
    for r, (_, p) in zip(bars, picks.iterrows()):
        h = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2, h + (0.002 if h >= 0 else -0.002), f"{h:+.1%}",
                ha="center", va="bottom" if h >= 0 else "top", fontsize=8, color=INK_2)
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(p.year)}\n{'long/short' if p.long_short else 'long-only'}\n|z|>{p.z_threshold:g} · lag {int(p.lag)}"
                        for p in picks.itertuples()], fontsize=8)
    lo, hi = picks["oos_return"].min(), picks["oos_return"].max()
    ax.set_ylim(min(0, lo) - 0.012, max(0, hi) + 0.012)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Out-of-sample return")
    ax.set_title("Walk-forward: parameters re-chosen each January on all prior data")
    ax.grid(axis="x", visible=False)
    return _save(fig, "walk_forward.png")


def bootstrap_hist(samples: np.ndarray, actual: float, placebo: dict) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.hist(samples, bins=60, color=BLUE, alpha=0.85, edgecolor=SURFACE, linewidth=0.4)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    ax.axvspan(lo, hi, color=GRID, alpha=0.5, zorder=0, lw=0)
    ax.axvline(0, color=INK, lw=1)
    ax.axvline(actual, color=ORANGE, lw=2)
    ax.text(0.99, 0.96, f"observed Sharpe  {actual:+.2f}\n95% CI  [{lo:+.2f}, {hi:+.2f}]\nshare of resamples ≤ 0  {(samples <= 0).mean():.0%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK_2, linespacing=1.5)
    ax.set_xlabel("Annualised Sharpe of resampled test-period returns")
    ax.set_ylabel("Resamples")
    ax.set_title(f"Test-period Sharpe is indistinguishable from zero (placebo p = {placebo['p_value']:.2f})")
    ax.title.set_fontsize(10)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.1f}"))
    return _save(fig, "bootstrap_sharpe.png")
