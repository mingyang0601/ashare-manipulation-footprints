"""Daily '庄家手法' flags per stock.

Outputs
  data/interim/wide/<var>.npy + dates.npy + codes.npy   wide (date x stock) matrices, for phase-window validation
  data/interim/tactics2_monthly.parquet                  extra month-end features (data up to that day only)

Daily flags (from that day's bar and earlier bars only):
  lu / ld      closed at limit-up / limit-down
  zhaban       touched limit-up intraday but closed >=1% below the high            (炸板)
  closehigh    up day closing within 0.5% of the day's high                          (尾盘拉高的日线代理)
  flatvol      volume > 2.5x prior-60-day median volume with |ret| < 1.5%           (放量滞涨 / 对倒的日线代理)
  heavydown    ret <= -3% on volume > 2x prior median                               (放量下跌)
  gapfade      opened >= 3% up, closed >= 3% below the open                         (高开低走)
  shake        intraday low <= -4% vs prev close but close >= -1%                   (盘中深砸收回 / 洗盘)
  ushadow, lshadow, amp   upper / lower shadow and (high-low), all / prev close
  relturn      turnover / prior-60-day median turnover
Month-end features: flatvol20, zhaban20, gapfade20, closehigh20x, lu_streak60, vspike20, ld60, relturn20
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402

W = f"{REPO}/data/interim/wide"
OUT_M = f"{REPO}/data/interim/tactics2_monthly.parquet"
VARS32 = ["close", "high", "low", "turnover", "relturn", "ret", "amp", "ushadow", "lshadow"]
FLAGS = ["lu", "ld", "zhaban", "closehigh", "flatvol", "heavydown", "gapfade", "shake"]


def limits(code, dates):
    if code.startswith(("688", "689")):
        return np.full(len(dates), 0.20)
    if code.startswith(("300", "301", "302")):
        return np.where(dates >= pd.Timestamp("2020-08-24"), 0.20, 0.10)
    return np.full(len(dates), 0.10)


def one(fp):
    d0 = F.load_daily(fp)
    if d0 is None:
        return None
    code = d0["code"].iloc[0]
    d = d0.set_index("date")
    pc = d["close"].shift(1)
    r = d["ret"]
    vol = d["volume"]
    medv = vol.rolling(60, min_periods=40).median().shift(1)
    medt = d["turnover"].rolling(60, min_periods=40).median().shift(1)
    st_like = r.abs().rolling(60, min_periods=40).max().shift(1) < 0.053
    eff = np.where(st_like, 0.05, limits(code, d.index))
    hi_r = d["high"] / pc - 1
    x = pd.DataFrame(index=d.index)
    for c in ("close", "high", "low", "turnover", "ret"):
        x[c] = d[c]
    x["relturn"] = d["turnover"] / medt
    x["amp"] = (d["high"] - d["low"]) / pc
    x["ushadow"] = (d["high"] - np.maximum(d["open"], d["close"])) / pc
    x["lshadow"] = (np.minimum(d["open"], d["close"]) - d["low"]) / pc
    lu = (d["close"] >= d["high"] * 0.9995) & (r >= eff - 0.004)
    x["lu"] = lu
    x["ld"] = (d["close"] <= d["low"] * 1.0005) & (r <= -(eff - 0.004))
    x["zhaban"] = (hi_r >= eff - 0.004) & ~lu & (d["close"] < d["high"] * 0.99)
    x["closehigh"] = (d["close"] >= d["high"] * 0.995) & (r > 0)
    x["flatvol"] = (vol > 2.5 * medv) & (r.abs() < 0.015)
    x["heavydown"] = (r <= -0.03) & (vol > 2 * medv)
    x["gapfade"] = (d["open"] / pc - 1 >= 0.03) & (d["close"] <= d["open"] * 0.97)
    x["shake"] = (d["low"] / pc - 1 <= -0.04) & (d["close"] >= pc * 0.99)
    for c in FLAGS:
        x[c] = x[c].astype("float32")
    x.iloc[0, x.columns.get_indexer(FLAGS)] = np.nan
    # month-end features
    m = pd.DataFrame(index=d.index)
    for c in ("flatvol", "zhaban", "gapfade"):
        m[c + "20"] = x[c].rolling(20, min_periods=15).sum()
    m["closehigh20x"] = x["closehigh"].rolling(20, min_periods=15).sum()
    grp = (~lu).cumsum()
    streak = lu.astype(int).groupby(grp).cumsum()
    m["lu_streak60"] = streak.rolling(60, min_periods=40).max()
    m["vspike20"] = (vol / medv).rolling(20, min_periods=15).max()
    m["ld60"] = x["ld"].rolling(60, min_periods=40).sum()
    m["relturn20"] = x["relturn"].rolling(20, min_periods=15).mean()
    me = m.groupby(m.index.to_period("M")).tail(1).copy()
    me["month"] = me.index.to_period("M").astype(str)
    me["code"] = code
    me = me.reset_index(drop=True).astype({c: "float32" for c in me.columns if c not in ("month", "code")})
    return code, x.astype("float32"), me


def main():
    files = sorted(glob.glob(f"{F.R}/daily/*.parquet"))
    os.makedirs(W, exist_ok=True)
    # master calendar = union of trading dates
    res, months = {}, []
    with Pool(2) as pool:
        for out in pool.imap_unordered(one, files, chunksize=16):
            if out is None:
                continue
            code, x, me = out
            res[code] = x
            months.append(me)
    pd.concat(months, ignore_index=True).to_parquet(OUT_M)
    print("monthly", sum(len(m) for m in months), flush=True)
    dates = sorted(set().union(*[set(x.index) for x in res.values()]))
    dates = pd.DatetimeIndex(dates)
    codes = sorted(res)
    np.save(f"{W}/dates.npy", dates.values.astype("datetime64[D]"))
    np.save(f"{W}/codes.npy", np.array(codes))
    pos = {c: i for i, c in enumerate(codes)}
    for v in VARS32 + FLAGS:
        dt = "float32" if v in VARS32 else "float16"
        a = np.full((len(dates), len(codes)), np.nan, dtype=dt)
        for c, x in res.items():
            idx = dates.get_indexer(x.index)
            a[idx, pos[c]] = x[v].values
        np.save(f"{W}/{v}.npy", a)
        print("saved", v, a.shape, flush=True)


if __name__ == "__main__":
    main()
