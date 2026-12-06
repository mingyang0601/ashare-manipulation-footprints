"""wind_features.py: turn the 1-minute bars in wind_raw/min1 into daily features (no prices) in wind_features.csv.
The CSV can be shared; the raw minute bars stay on your machine.

Per stock-day:
  day_ret            close / previous session's close - 1 (empty if the previous session is missing)
  tail30_ret         close / price at 14:30 - 1                         (closing push)
  tail30_share       on up days, tail30_ret / day_ret                   (share of the day's gain made in the last 30 minutes)
  open5_ret          price at 09:35 / open - 1                          (push or fade in the first 5 minutes)
  gap_open           open / previous close - 1                          (opening-auction gap)
  flat_spike_n       minutes with volume >= 10x the day's median minute and |minute return| <= 0.05%
                     (volume without price change, a proxy for wash trades)
  pump_revert_n      times the price rises >= 3% within 10 minutes and then falls >= 2% within the next 30
  top10min_vol_share share of the day's volume traded in its 10 busiest minutes
  min_at_limit       minutes closing at the limit-up price (within 0.01 yuan)  (how long the limit was held)
  limit_breaks       times the limit-up price was hit and then lost
Usage: python wind_features.py
"""
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "wind_raw" / "min1"


def limit_pct(code, day):
    if code.startswith(("688", "689")):
        return 0.20
    if code.startswith(("300", "301", "302")) and day >= pd.Timestamp("2020-08-24"):
        return 0.20
    if code.startswith(("4", "8", "92")):
        return 0.30
    return 0.10


def day_feats(code, df, prev_close):
    df = df.sort_index()
    c, v = df["close"].astype(float), df["volume"].astype(float)
    day = pd.Timestamp(df.index[0]).normalize()
    f = {"code": code, "date": day.date()}
    close, open_ = c.iloc[-1], float(df["open"].iloc[0])
    f["day_ret"] = close / prev_close - 1 if prev_close else np.nan
    p1430 = c[c.index <= day + pd.Timedelta(hours=14, minutes=30)]
    f["tail30_ret"] = close / p1430.iloc[-1] - 1 if len(p1430) else np.nan
    f["tail30_share"] = f["tail30_ret"] / f["day_ret"] if f["day_ret"] and f["day_ret"] > 0.005 else np.nan
    p0935 = c[c.index <= day + pd.Timedelta(hours=9, minutes=35)]
    f["open5_ret"] = p0935.iloc[-1] / open_ - 1 if len(p0935) and open_ else np.nan
    f["gap_open"] = open_ / prev_close - 1 if prev_close else np.nan
    r = c.pct_change().fillna(0)
    med = v[v > 0].median() if (v > 0).any() else np.nan
    f["flat_spike_n"] = int(((v >= 10 * med) & (r.abs() <= 0.0005)).sum()) if med == med else np.nan
    arr = c.values
    n = 0
    for i in range(len(arr) - 10):
        up = arr[i + 10] / arr[i] - 1
        if up >= 0.03 and len(arr[i + 10:i + 41]) and arr[i + 10:i + 41].min() / arr[i + 10] - 1 <= -0.02:
            n += 1
    f["pump_revert_n"] = n
    f["top10min_vol_share"] = float(v.nlargest(10).sum() / v.sum()) if v.sum() > 0 else np.nan
    if prev_close:
        lim = round(prev_close * (1 + limit_pct(code, day)) + 1e-9, 2)
        at = (c >= lim - 0.01)
        f["min_at_limit"] = int(at.sum())
        f["limit_breaks"] = int(((at.shift(1, fill_value=False)) & ~at).sum())
    return f


def main():
    rows = []
    for d in sorted(RAW.glob("*")):
        code = d.name
        prev, prev_day = None, None
        for fp in sorted(d.glob("*.parquet")):
            df = pd.read_parquet(fp)
            df.columns = [x.lower() for x in df.columns]
            if df.empty or "close" not in df:
                continue
            day = pd.Timestamp(fp.stem)
            ok = prev_day is not None and (day - prev_day).days <= 10  # previous saved day must be the prior session
            rows.append(day_feats(code, df, prev if ok else None))
            prev, prev_day = float(df["close"].iloc[-1]), day
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "wind_features.csv", index=False, float_format="%.6f")
    print("wrote", len(out), "rows to", HERE / "wind_features.csv")


if __name__ == "__main__":
    main()
