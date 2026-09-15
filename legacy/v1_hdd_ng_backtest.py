import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
import matplotlib.pyplot as plt

# -------------------- Settings --------------------
WEATHER_CSV = "vancouver_yvr_hourly_weather.csv"  # your file
BASE_C = 18.0            # HDD base temp (18°C ~ 65°F)
TRAIN_END = "2021-12-31" # train: <= this date ; test: after
THRESHOLDS = [0.5, 1.0, 1.5, 2.0]   # z-score cutoffs for HDD
LAGS = [0, 1, 2, 3, 4, 5]           # wait this many days after signal
COST_BPS = 2                        # 2 bps per trade (round-trip)
TARGET = "NG=F"                     # Henry Hub front-month futures
# --------------------------------------------------

def load_weather(path):
    w = pd.read_csv(path, parse_dates=["DateTime"])
    if "Temp (°C)" not in w.columns:
        raise SystemExit(f"Expected 'Temp (°C)' in {path}. Found: {list(w.columns)}")
    daily = (w.set_index("DateTime")
               .resample("D")
               .agg({"Temp (°C)": "mean"}))
    daily.columns = ["temp_c"]
    # HDD = max(0, base - temp)
    daily["HDD"] = (BASE_C - daily["temp_c"]).clip(lower=0.0)
    # 30d z-score of HDD (avoid divide-by-zero)
    mean30 = daily["HDD"].rolling(30, min_periods=20).mean()
    std30  = daily["HDD"].rolling(30, min_periods=20).std().replace(0, np.nan)
    daily["z_hdd30"] = (daily["HDD"] - mean30) / std30
    return daily.dropna(subset=["z_hdd30"])

def load_prices(ticker, start_date):
    px = yf.download(
        ticker,
        start=str(start_date),
        auto_adjust=True,   # 'Close' adjusted
        progress=False,
        group_by="column",
        threads=False,
    )
    if px.empty:
        raise SystemExit(f"No data returned for {ticker}.")
    # Force a single Series
    if isinstance(px, pd.DataFrame):
        if "Close" in px.columns:
            s = px["Close"].astype(float)
        elif "Adj Close" in px.columns:
            s = px["Adj Close"].astype(float)
        else:
            num_cols = px.select_dtypes("number").columns
            if len(num_cols) == 0:
                raise SystemExit(f"No numeric price columns for {ticker}: {list(px.columns)}")
            s = px[num_cols[0]].astype(float)
    else:
        s = px.astype(float)
    s = s.squeeze()              # in case it's (n,1)
    s.name = ticker              # <-- set name directly
    ret1 = s.pct_change().shift(-1)
    ret1.name = "ret1"           # <-- and here too
    return s, ret1

def metrics(returns):
    r = returns.dropna()
    if r.empty:
        return {"tot": np.nan, "sharpe": np.nan, "dd": np.nan, "trades": 0, "years": np.nan}
    eq = (1 + r).cumprod()
    tot = eq.iloc[-1] - 1
    vol = r.std(ddof=0)
    sharpe = (r.mean() / vol * np.sqrt(252)) if vol > 0 else np.nan
    peak = eq.cummax()
    dd = ((eq / peak) - 1).min()
    years = len(r) / 252
    return {"tot": float(tot), "sharpe": float(sharpe), "dd": float(dd), "years": float(years)}

def backtest(signal, ret1, lag, cost_bps=0.0):
    # Use today's signal to take return lag days later
    trade = signal.astype(float) * ret1.shift(lag)
    # subtract simple per-trade cost
    cost = (cost_bps * 1e-4) * signal.astype(float)
    trade = trade - cost
    return trade

def grid_search(df_train, thresholds, lags, cost_bps):
    rows = []
    for th in thresholds:
        sig = (df_train["z_hdd30"] > th).astype(int)
        ntr = int(sig.sum())
        for L in lags:
            ret = backtest(sig, df_train["ret1"], lag=L, cost_bps=cost_bps)
            m = metrics(ret)
            m.update({"th": th, "lag": L, "trades": ntr})
            rows.append(m)
    res = pd.DataFrame(rows).sort_values(["sharpe","tot"], ascending=[False, False])
    return res

def run():
    daily = load_weather(WEATHER_CSV)
    px, ret1 = load_prices(TARGET, daily.index.min().date())
    df = daily.join(px).join(ret1).dropna(subset=["ret1"])  # use market trading days only

    # Split
    df_train = df.loc[:TRAIN_END].copy()
    df_test  = df.loc[pd.to_datetime(TRAIN_END) + pd.Timedelta(days=1):].copy()

    if df_train.empty or df_test.empty:
        raise SystemExit("Train or test split ended up empty—check the date ranges.")

    print(f"Train: {df_train.index.min().date()} → {df_train.index.max().date()}  ({len(df_train)} rows)")
    print(f"Test : {df_test.index.min().date()}  → {df_test.index.max().date()}   ({len(df_test)} rows)")

    # Grid search on train
    res = grid_search(df_train, THRESHOLDS, LAGS, COST_BPS)
    res.to_csv("hdd_ng_grid_train.csv", index=False)
    print("Saved grid results → hdd_ng_grid_train.csv")
    best = res.iloc[0]
    th_best, lag_best = float(best["th"]), int(best["lag"])
    print(f"Best (train): z-thresh={th_best}, lag={lag_best}, Sharpe={best['sharpe']:.2f}, "
          f"TotRet={best['tot']:.2%}, Trades={int(best['trades'])}, MaxDD={best['dd']:.2%}")

    # Build signals with best params
    sig_train = (df_train["z_hdd30"] > th_best).astype(int)
    sig_test  = (df_test["z_hdd30"]  > th_best).astype(int)

    ret_train = backtest(sig_train, df_train["ret1"], lag_best, cost_bps=COST_BPS)
    ret_test  = backtest(sig_test,  df_test["ret1"],  lag_best, cost_bps=COST_BPS)

    m_train = metrics(ret_train)
    m_test  = metrics(ret_test)

    print("\n=== Out-of-sample (TEST) ===")
    print(f"Sharpe:   {m_test['sharpe']:.2f}")
    print(f"TotRet:   {m_test['tot']:.2%}")
    print(f"Max DD:   {m_test['dd']:.2%}")
    print(f"Trades:   {int(sig_test.sum())}")
    print(f"Years:    {m_test['years']:.2f}")

    # Save equity curve (train & test concatenated)
    eq_train = (1 + ret_train.fillna(0)).cumprod()
    eq_test  = (1 + ret_test.fillna(0)).cumprod()
    eq = pd.concat([eq_train, eq_test])
    eq.name = "Strategy"
    bh = (1 + df.loc[eq.index, "ret1"].fillna(0)).cumprod()
    bh.name = "BuyHold"

    out = pd.concat([eq, bh], axis=1)
    out.to_csv("hdd_ng_equity_curve.csv")
    print("Saved equity curve → hdd_ng_equity_curve.csv")

    # Plot
    plt.figure()
    out["Strategy"].plot(label="Strategy")
    out["BuyHold"].plot(label="Buy & Hold", alpha=0.8)
    plt.legend()
    plt.title(f"HDD signal on {TARGET} | best z>{th_best}, lag={lag_best} (train→test)")
    plt.xlabel("Date"); plt.ylabel("Index (start=1.0)")
    plt.tight_layout()
    plt.savefig("hdd_ng_equity_curve.png", dpi=140)
    print("Saved plot → hdd_ng_equity_curve.png")
    plt.show()

if __name__ == "__main__":
    run()