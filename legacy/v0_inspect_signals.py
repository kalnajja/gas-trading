# inspect_signals.py — works with weather_ng_signals.csv (no DateTime column)
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

CSV = "weather_ng_signals.csv"

df = pd.read_csv(CSV)

# Clean up any index column saved to CSV
for c in ["Unnamed: 0", "index", "Index"]:
    if c in df.columns:
        df = df.drop(columns=[c])

required = ["temp_c", "UNG", "ret1", "signal_long", "strat_ret"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns in {CSV}: {missing}")

# Use a simple integer index as timeline (trading days)
df["t"] = np.arange(len(df))  # 0..N-1
df = df.set_index("t")

# Equity curves
eq_strat = (1 + df["strat_ret"].fillna(0)).cumprod()
eq_hold  = (df["UNG"] / df["UNG"].iloc[0])

# Stats
total_return_strat = eq_strat.iloc[-1] - 1
total_return_hold  = eq_hold.iloc[-1] - 1

# Daily Sharpe (approx) with 252 trading days/year
daily_rets = df["strat_ret"].fillna(0)
if daily_rets.std(ddof=0) > 0:
    sharpe = (daily_rets.mean() / daily_rets.std(ddof=0)) * np.sqrt(252)
else:
    sharpe = np.nan

win_rate = (daily_rets > 0).mean()
n_trades = int(df["signal_long"].sum())

print(f"Strategy total return: {total_return_strat:.2%}")
print(f"Buy & hold UNG:       {total_return_hold:.2%}")
print(f"Win rate:             {win_rate:.1%}")
print(f"Trades:               {n_trades}")
print(f"Sharpe (daily, ~252): {sharpe:.2f}")

# Save list of trades to review
trades = df[df["signal_long"] == 1][["temp_c", "UNG", "ret1", "strat_ret"]].copy()
trades.to_csv("trades_review.csv")
print("Saved: trades_review.csv")

# Plot and save equity curves
plt.figure()
eq_strat.plot(label="Strategy", linewidth=1.6)
eq_hold.plot(label="Buy & Hold", linewidth=1.2)
plt.legend()
plt.title("Weather Signal vs Buy & Hold (index over trading days)")
plt.xlabel("t (trading days)")
plt.ylabel("Equity (start = 1.0)")
plt.tight_layout()

out_img = Path("equity_curves.png")
plt.savefig(out_img, dpi=140)
print(f"Saved: {out_img}")
plt.show()