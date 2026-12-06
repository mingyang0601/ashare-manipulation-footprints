"""Monthly stock features from daily data, computed only with information available at each month-end.

Pass 1: equal-weighted market daily return (stocks past their first 60 trading days).
Pass 2: per-stock rolling features, sampled at month-ends -> data/interim/features_monthly.parquet
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import os

import numpy as np
import pandas as pd

R = f"{REPO}/data/raw/mkt"
OUT = f"{REPO}/data/interim"
START = "2014-01-01"


def load_daily(fp):
    df = pd.read_parquet(fp)
    if df.empty:
        return None
    code = os.path.basename(fp)[:6]
    if "src" not in df.columns or (df["src"] == "tx").all():
        df = df.rename(columns={"date": "date"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    for c in ("open", "close", "high", "low", "volume", "turnover", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    df = df[(df["volume"] > 0) & (df["close"] > 0)]
    if len(df) < 80:
        return None
    df["code"] = code
    df["ret"] = df["close"].pct_change()
    df["age"] = np.arange(len(df))
    return df[["code", "date", "open", "close", "high", "low", "volume", "turnover", "amount", "ret", "age"]]


def limit_of(code, d):
    if code.startswith(("688", "689")):
        return 0.20
    if code.startswith(("300", "301")) and d >= pd.Timestamp("2020-08-24"):
        return 0.20
    return 0.10


def market_return(files):
    rets = {}
    for fp in files:
        df = load_daily(fp)
        if df is None:
            continue
        s = df.set_index("date")["ret"].where(df.set_index("date")["age"] >= 60)
        rets[df["code"].iloc[0]] = s.astype("float32")
    wide = pd.DataFrame(rets)
    wide = wide.clip(-0.21, 0.21)  # guard against bad prints / resumption jumps
    return wide.mean(axis=1).rename("mret")


def stock_features(df, mret):
    code = df["code"].iloc[0]
    d = df.set_index("date").join(mret, how="left")
    r, m = d["ret"], d["mret"]
    lim = np.array([limit_of(code, x) for x in d.index])
    # ST-like 5% limit: max |ret| over prior 60d stays within 5.3%
    st_like = r.abs().rolling(60, min_periods=40).max().shift(1) < 0.053
    eff_lim = np.where(st_like, 0.05, lim)
    at_high = (d["close"] >= d["high"] * 0.9995)
    lu = (at_high & (r >= eff_lim - 0.004)).astype(float)
    on = d["open"] / d["close"].shift(1) - 1           # overnight return
    lv = np.log(d["volume"])
    f = pd.DataFrame(index=d.index)
    f["r20"] = d["close"].pct_change(20)
    f["r60"] = d["close"].pct_change(60)
    f["r120"] = d["close"].pct_change(120)
    mcum = (1 + m.fillna(0)).cumprod()
    f["xr60"] = f["r60"] - mcum.pct_change(60)
    cov = r.rolling(60, min_periods=40).cov(m)
    var_m = m.rolling(60, min_periods=40).var()
    var_r = r.rolling(60, min_periods=40).var()
    f["r2_60"] = (cov ** 2) / (var_m * var_r)
    f["ivol60"] = np.sqrt(var_r * (1 - f["r2_60"].clip(0, 1)))
    f["turn20"] = d["turnover"].rolling(20, min_periods=15).mean()
    f["turn_ratio"] = f["turn20"] / d["turnover"].rolling(120, min_periods=80).mean()
    f["amihud60"] = (r.abs() / d["amount"]).rolling(60, min_periods=40).mean() * 1e9
    f["lu20"] = lu.rolling(20, min_periods=1).sum()
    f["lu60"] = lu.rolling(60, min_periods=1).sum()
    f["close_high20"] = (at_high & (r > 0)).astype(float).rolling(20, min_periods=15).mean()
    f["on_mean20"] = on.rolling(20, min_periods=15).mean()
    f["smooth60"] = r.rolling(60, min_periods=40).sum().abs() / r.abs().rolling(60, min_periods=40).sum()
    f["ac1_60"] = r.rolling(60, min_periods=40).corr(r.shift(1))
    f["pv_corr60"] = r.rolling(60, min_periods=40).corr(lv.diff())
    f["dd120"] = d["close"] / d["close"].rolling(120, min_periods=60).max() - 1
    f["log_fmcap"] = np.log((d["amount"] / d["turnover"].replace(0, np.nan)).rolling(20, min_periods=10).median())
    f["log_price"] = np.log((d["amount"] / d["volume"]).rolling(20, min_periods=10).mean())
    f["close"] = d["close"]
    f["age"] = d["age"]
    f["n_days_m"] = 1.0
    # month-end sampling (last trading day each month)
    me = f.groupby(f.index.to_period("M")).tail(1).copy()
    me["n_days_m"] = f["n_days_m"].groupby(f.index.to_period("M")).sum().values
    me["month"] = me.index.to_period("M").astype(str)
    me["code"] = code
    return me.reset_index(drop=True)


def main():
    files = sorted(glob.glob(f"{R}/daily/*.parquet"))
    mret = market_return(files)
    mret.to_frame().to_parquet(f"{OUT}/market_ret.parquet")
    out = []
    for i, fp in enumerate(files):
        df = load_daily(fp)
        if df is None:
            continue
        out.append(stock_features(df, mret).astype({c: "float32" for c in ("r20", "r60", "r120", "xr60", "r2_60",
                                                                              "ivol60", "turn20", "turn_ratio",
                                                                              "amihud60", "smooth60", "ac1_60",
                                                                              "pv_corr60", "dd120", "log_fmcap",
                                                                              "log_price", "on_mean20",
                                                                              "close_high20")}))
        if i % 1000 == 0:
            print("features", i, flush=True)
    feat = pd.concat(out, ignore_index=True)
    feat.to_parquet(f"{OUT}/features_monthly.parquet")
    print("rows", len(feat), "stocks", feat["code"].nunique(), "months", feat["month"].nunique())


if __name__ == "__main__":
    main()
