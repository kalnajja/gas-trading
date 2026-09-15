import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

WEATHER_CSV   = "vancouver_yvr_hourly_weather.csv"
BASE_C        = 18.0
TRAIN_END     = "2021-12-31"
LAGS          = [0, 1, 2]
Z_THRESHOLDS  = [0.5, 1.0, 1.5, 2.0]
INCLUDE_SHORT = True
TICKER        = "NG=F"
COST_BPS      = 2.0
TARGET_VOL    = 0.10
VOL_LB        = 20
POS_CAP       = 1.5
HEAT_MON      = {10, 11, 12, 1, 2, 3}

def load_weather(path):
    w = pd.read_csv(path, parse_dates=["DateTime"])
    tcol = "Temp (°C)" if "Temp (°C)" in w.columns else w.select_dtypes("number").columns[0]
    d = w.set_index("DateTime").resample("D").agg({tcol: "mean"}).rename(columns={tcol: "temp"})
    d["HDD"] = (BASE_C - d["temp"]).clip(lower=0.0)
    m, s = d["HDD"].rolling(30, min_periods=20).mean(), d["HDD"].rolling(30, min_periods=20).std()
    d["z"] = (d["HDD"] - m) / s.replace(0, np.nan)
    d["heat"] = d.index.month.isin(HEAT_MON).astype(int)
    return d.dropna(subset=["z"])

def load_prices(ticker, start_date):
    px = yf.download(ticker, start=str(start_date), auto_adjust=True, progress=False, threads=False)
    if px.empty: raise SystemExit(f"No data for {ticker}")
    if isinstance(px, pd.DataFrame):
        if "Close" in px: s = px["Close"].astype(float)
        elif "Adj Close" in px: s = px["Adj Close"].astype(float)
        else: s = px.select_dtypes("number").iloc[:, 0].astype(float)
    else:
        s = px.astype(float)
    s.name = ticker
    r1 = s.pct_change().shift(-1).rename("ret1")
    return s, r1

def ann_vol(x): return x * np.sqrt(252)

def size_positions(sig, ret1, tgt=TARGET_VOL, lb=VOL_LB, cap=POS_CAP):
    vol = ann_vol(ret1.rolling(lb).std()).replace(0, np.nan)
    scale = (tgt / vol).clip(upper=cap).fillna(0.0)
    return sig.astype(float) * scale

def pnl(pos, ret_shifted, cost_bps=COST_BPS):
    turn = pos.diff().abs().fillna(pos.abs())
    cost = (cost_bps * 1e-4) * turn
    return pos * ret_shifted - cost

def stats(returns):
    r = returns.dropna()
    if r.empty: return dict(tot=np.nan, sharpe=np.nan, dd=np.nan, years=np.nan)
    eq = (1 + r).cumprod()
    tot = eq.iloc[-1] - 1
    vol = r.std(ddof=0)
    sharpe = (r.mean() / vol * np.sqrt(252)) if vol > 0 else np.nan
    dd = ((eq / eq.cummax()) - 1).min()
    yrs = len(r) / 252
    return dict(tot=float(tot), sharpe=float(sharpe), dd=float(dd), years=float(yrs))

def signal(df, z_th, short_ok):
    long = (df["z"] >  z_th).astype(int)
    if short_ok:
        short = (df["z"] < -z_th).astype(int)
        s = long - short
    else:
        s = long
    return s * df["heat"]

def grid_train(df, lags, ths, short_ok):
    out = []
    for L in lags:
        for th in ths:
            sig = signal(df, th, short_ok)
            pos = size_positions(sig, df["ret1"])
            rets = pnl(pos, df["ret1"].shift(L))
            m = stats(rets)
            m.update(lag=L, th=th, kind="long_short" if short_ok else "long_only",
                     trades=int((sig.diff().abs() > 0).sum()))
            out.append(m)
    return pd.DataFrame(out).sort_values(["sharpe","tot"], ascending=[False, False])

def run():
    d = load_weather(WEATHER_CSV)
    px, r1 = load_prices(TICKER, d.index.min().date())
    df = d.join(px).join(r1).dropna(subset=["ret1"])

    tr, te = df.loc[:TRAIN_END], df.loc[pd.to_datetime(TRAIN_END)+pd.Timedelta(days=1):]

    res = pd.concat([
        grid_train(tr, LAGS, Z_THRESHOLDS, False),
        grid_train(tr, LAGS, Z_THRESHOLDS, True)
    ], ignore_index=True).sort_values(["sharpe","tot"], ascending=[False, False])
    res.to_csv("v2_grid_train.csv", index=False)

    best = res.iloc[0]
    kind, th, lag = best["kind"], float(best["th"]), int(best["lag"])
    short_ok = (kind == "long_short")

    sig_tr, sig_te = signal(tr, th, short_ok), signal(te, th, short_ok)
    pos_tr, pos_te = size_positions(sig_tr, tr["ret1"]), size_positions(sig_te, te["ret1"])
    ret_tr, ret_te = pnl(pos_tr, tr["ret1"].shift(lag)), pnl(pos_te, te["ret1"].shift(lag))

    m_te = stats(ret_te)
    print(f"Best(train): {kind}, z>{th}, lag={lag}")
    print(f"OOS: Sharpe {m_te['sharpe']:.2f} | TotRet {m_te['tot']:.2%} | MaxDD {m_te['dd']:.2%} | Years {m_te['years']:.2f}")

    eq = pd.concat([(1+ret_tr.fillna(0)).cumprod(), (1+ret_te.fillna(0)).cumprod()]).rename("Strategy")
    bh = (1 + df.loc[eq.index, "ret1"].fillna(0)).cumprod().rename("BuyHold")
    pd.concat([eq, bh], axis=1).to_csv("v2_equity_curve.csv")

    plt.figure()
    eq.plot(label="Strategy"); bh.plot(label="Buy & Hold", alpha=0.8)
    plt.legend(); plt.xlabel("Date"); plt.ylabel("Index (start=1.0)")
    plt.title(f"HDD signal on {TICKER} | {kind}, z>{th}, lag={lag}")
    plt.tight_layout(); plt.savefig("v2_equity_curve.png", dpi=140)
    print("Saved: v2_grid_train.csv, v2_equity_curve.csv, v2_equity_curve.png")

if __name__ == "__main__":
    run()