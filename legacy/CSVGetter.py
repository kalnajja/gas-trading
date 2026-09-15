# CSVGetter.py — Robust ECCC hourly weather downloader (Vancouver Intl A)
import time
import pandas as pd
import requests
from io import StringIO

# ==== SETTINGS ====
STATION_ID = 51442          # Vancouver Intl A (YVR)
YEARS = range(2015, 2026)   # Change range if you want
MONTHS = range(1, 13)       # 1–12 months
BASE = "https://climate.weather.gc.ca/climate_data/bulk_data_e.html"
BASE_PARAMS = {"format": "csv", "stationID": STATION_ID, "timeframe": 1}  # 1=hourly
HEADERS = {"User-Agent": "Mozilla/5.0"}
# ===================

def find_datetime_col(columns):
    """Find a column that contains both 'date' and 'time' (case-insensitive)."""
    for c in columns:
        lc = c.lower()
        if "date" in lc and "time" in lc:
            return c
    return None

dfs = []
for y in YEARS:
    for m in MONTHS:
        params = {**BASE_PARAMS, "Year": y, "Month": f"{m:02d}"}
        print(f"Downloading {y}-{m:02d} ...", end=" ")
        r = requests.get(BASE, params=params, headers=HEADERS, timeout=60)

        if r.status_code != 200 or "Date" not in r.text:
            print("skip (no data)")
            continue

        # Read CSV and clean column names
        df = pd.read_csv(StringIO(r.text), dtype=str)
        df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]

        # Find the Date/Time column
        dt_col = find_datetime_col(df.columns)
        if not dt_col:
            print(f"skip (no Date/Time col) — Cols: {list(df.columns)[:8]}")
            continue

        # Parse Date/Time
        df["DateTime"] = pd.to_datetime(df[dt_col], errors="coerce")
        df = df.dropna(subset=["DateTime"])

        # Keep only relevant columns if they exist
        keep_cols = ["DateTime", "Temp (°C)", "Rel Hum (%)", "Wind Spd (km/h)",
                     "Stn Press (kPa)", "Total Precip (mm)", "Weather"]
        cols_present = ["DateTime"] + [c for c in keep_cols if c in df.columns and c != "DateTime"]
        df = df[cols_present]

        dfs.append(df)
        print(f"ok ({len(df)} rows)")
        time.sleep(0.2)  # be polite to the server

if not dfs:
    raise SystemExit("No data downloaded. Try opening a single month in browser to check availability.")

# Combine and sort
weather = pd.concat(dfs, ignore_index=True).sort_values("DateTime")
weather.to_csv("vancouver_yvr_hourly_weather.csv", index=False)

print(f"✅ Saved vancouver_yvr_hourly_weather.csv with {len(weather):,} rows")