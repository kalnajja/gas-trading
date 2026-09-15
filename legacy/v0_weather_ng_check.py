import pandas as pd
import yfinance as yf

# ---- Load weather ----
w = pd.read_csv("vancouver_yvr_hourly_weather.csv", parse_dates=["DateTime"])

daily = (w.set_index("DateTime")
           .resample("D")
           .agg({"Temp (°C)":"mean"}))
daily.columns = ["temp_c"]

# ---- Download UNG (adjusted Close) with simple columns ----
ung = yf.download(
    "UNG",
    start=str(daily.index.min().date()),
    progress=False,
    auto_adjust=True,
    group_by="column",
    threads=False,
)

if ung.empty:
    raise SystemExit("No UNG data from yfinance.")

# pick a price column, then squeeze to 1-D
if isinstance(ung, pd.DataFrame):
    if "Close" in ung.columns:
        px = ung[["Close"]]           # DataFrame (n,1)
    elif "Adj Close" in ung.columns:
        px = ung[["Adj Close"]]
    else:
        num_cols = ung.select_dtypes("number").columns
        px = ung[[num_cols[0]]]
    px = px.squeeze("columns")        # -> Series (n,)
else:
    px = ung
px = px.astype(float)
px.name = "UNG"

# ---- Merge & target ----
df = daily.join(px, how="inner")
df["ret1"] = df["UNG"].pct_change().shift(-1)  # next-day return

# ---- Simple temperature signal ----
df["temp_7d"] = df["temp_c"].rolling(7, min_periods=5).mean()
df["delta"]   = df["temp_7d"] - df["temp_c"]
df["signal_long"] = (df["delta"] > 5).astype(int)

# ---- Performance ----
df["strat_ret"] = df["signal_long"] * df["ret1"]
cum_strat  = (1 + df["strat_ret"].fillna(0)).prod() - 1
cum_hold   = (df["UNG"].iloc[-1] / df["UNG"].iloc[0]) - 1
win_rate   = (df["strat_ret"] > 0).mean()
n_trades   = int(df["signal_long"].sum())

print("Columns used: temp='Temp (°C)' precip=None")
print(f"Strategy total return: {cum_strat:.2%}")
print(f"Buy & hold UNG:       {cum_hold:.2%}")
print(f"Win rate:             {win_rate:.1%}")
print(f"Trades:               {n_trades}")

df.to_csv("weather_ng_signals.csv")
print("✅ Saved: weather_ng_signals.csv")