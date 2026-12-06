"""wind_pull.py: download 1-minute bars from a Wind terminal (run on a machine with Wind installed and logged in).

Two modes:
  windows  every window in a CSV with columns code,start,end (for example labelled windows plus same-size
           controls), padded by 5 trading days on each side; only windows starting on or after --from
  codes    every trading day from --start to --end for the codes in a CSV with a column `code`

Usage:
  python wind_pull.py windows --windows label_windows.csv --from 2021-01-01
  python wind_pull.py codes --codes my_codes.csv --start 2025-01-01 --end 2025-06-30

Output: wind_raw/min1/<code>/<YYYYMMDD>.parquet (one file per stock-day) and wind_raw/pull_log.csv.
Stops after 20 consecutive errors (quota, disconnects); re-runs skip files already saved.
Raw minute bars stay on your machine; wind_features.py turns them into daily features without prices.
Needs the Wind Python/API entitlement: without it w.start() returns error -40520005.
"""
import argparse
import csv
import datetime as dt
import pathlib
import time

import pandas as pd
from WindPy import w

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "wind_raw" / "min1"
LOG = HERE / "wind_raw" / "pull_log.csv"
FIELDS = "open,high,low,close,volume,amt"


def wcode(c):
    c = str(c).zfill(6)
    return c + (".SH" if c.startswith(("6", "9")) else ".BJ" if c.startswith(("4", "8", "92")) else ".SZ")


def trading_days(start, end):
    err, df = w.tdays(start, end, "", usedf=True)
    if err != 0 or df is None:
        raise SystemExit(f"tdays failed: ErrorCode={err}")
    return [pd.Timestamp(x).date() for x in df.iloc[:, 0]]


def pull_day(code, day):
    out = RAW / code / f"{day:%Y%m%d}.parquet"
    if out.exists():
        return "skip"
    err, df = w.wsi(wcode(code), FIELDS, f"{day} 09:25:00", f"{day} 15:00:00", "BarSize=1", usedf=True)
    if err != 0:
        return f"err{err}"
    if df is None or df.empty:
        return "empty"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return "ok"


def run(jobs):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    bad = 0
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["time", "code", "day", "status"])
        for i, (code, day) in enumerate(jobs):
            st = pull_day(code, day)
            wr.writerow([dt.datetime.now().isoformat(timespec="seconds"), code, day, st])
            bad = bad + 1 if st.startswith("err") else 0
            if bad >= 20:
                print("20 errors in a row, stopping. The last lines of pull_log.csv show the error codes.")
                return
            if i % 200 == 0:
                f.flush()
                print(i, "/", len(jobs), code, day, st, flush=True)
            if st == "ok":
                time.sleep(0.2)


def main():
    ap = argparse.ArgumentParser(description="Download 1-minute bars from Wind.")
    ap.add_argument("mode", choices=["windows", "codes"])
    ap.add_argument("--windows", help="CSV with columns code,start,end (windows mode)")
    ap.add_argument("--codes", help="CSV with a column code (codes mode)")
    ap.add_argument("--start", help="first day (codes mode)")
    ap.add_argument("--end", default=str(dt.date.today()), help="last day (codes mode)")
    ap.add_argument("--from", dest="since", default="2016-01-01", help="earliest window start (windows mode)")
    a = ap.parse_args()
    r = w.start(waitTime=60)
    if r.ErrorCode != 0:
        raise SystemExit(f"Could not connect to Wind: {r.ErrorCode}")
    jobs = []
    if a.mode == "codes":
        if not (a.codes and a.start):
            raise SystemExit("codes mode needs --codes and --start")
        days = trading_days(a.start, a.end)
        codes = pd.read_csv(a.codes, dtype={"code": str})["code"]
        jobs = [(c, d) for c in codes for d in days]
    else:
        if not a.windows:
            raise SystemExit("windows mode needs --windows")
        win = pd.read_csv(a.windows, dtype={"code": str})
        win = win[win["start"] >= a.since]
        cal = trading_days(str((pd.Timestamp(a.since) - pd.Timedelta(days=30)).date()), str(dt.date.today()))
        for r_ in win.itertuples(index=False):
            s, e = pd.Timestamp(r_.start).date(), pd.Timestamp(r_.end).date()
            i0 = max(0, next(i for i, d in enumerate(cal) if d >= s) - 5)
            i1 = min(len(cal) - 1, max(i for i, d in enumerate(cal) if d <= e) + 5)
            jobs += [(r_.code, d) for d in cal[i0:i1 + 1]]
        jobs = list(dict.fromkeys(jobs))
    print("jobs (stock-days):", len(jobs))
    run(jobs)
    w.stop()


if __name__ == "__main__":
    main()
