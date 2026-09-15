"""Command line: `python -m gasweather {run,download-weather,download-prices}`."""
from __future__ import annotations

import argparse

from . import config as C


def main() -> None:
    parser = argparse.ArgumentParser(prog="gasweather", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="run the full study and regenerate results/")
    w = sub.add_parser("download-weather", help="refresh data/raw/vancouver_yvr_hourly_weather.csv from ECCC")
    w.add_argument("--start-year", type=int, default=2015)
    p = sub.add_parser("download-prices", help="refresh data/raw/ng_f_yahoo_daily.csv from Yahoo Finance")
    p.add_argument("--start", default="2014-12-01")
    p.add_argument("--end", default=None)
    args = parser.parse_args()

    if args.cmd == "run":
        from .pipeline import run

        run()
    elif args.cmd == "download-weather":
        from .download import download_weather

        download_weather(args.start_year).to_csv(C.WEATHER_CSV, index=False)
        print(f"wrote {C.WEATHER_CSV}")
    elif args.cmd == "download-prices":
        from .download import download_prices

        download_prices(args.start, args.end).to_csv(C.PRICES_CSV, float_format="%.4f")
        print(f"wrote {C.PRICES_CSV}")


if __name__ == "__main__":
    main()
