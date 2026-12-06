"""'庄家手法' features from daily bars, sampled at month-ends (data up to that day only).

换筹码/吸筹  turn_sum60   60-day cumulative turnover (x float)
            absorb60     turn_sum60 / max(60-day price range, 5%)  -> heavy turnover inside a narrow box
            chip_width90 width of the price band holding 90% of chips / close  (turnover-decay cost distribution)
            profit_ratio share of chips bought below the current close
洗盘        shake20      days (of 20) with an intraday dip >=4% below prev close that closes >= prev close -1%
            pullback_lv60 days (of 60) falling >=3% on volume <70% of the 60-day median while above the 60-day MA
            lshadow20    mean lower shadow / prev close
震荡        amp20        mean daily amplitude (high-low)/prev close
            osc60        sum|ret| / (|60-day return| + 2%)
出货        ushadow20    mean upper shadow / prev close
            heavydown20  days (of 20) falling >=3% on >2x median volume within 15% of the 120-day high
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

OUT = f"{REPO}/data/interim/tactics_monthly.parquet"
NB = 80


def chips(d):
    """Turnover-decay chip distribution on a log-price grid; returns width90 and profit ratio per day."""
    lo, hi = np.log(d["low"].clip(lower=1e-6)).values, np.log(d["high"].clip(lower=1e-6)).values
    grid = np.linspace(lo.min(), hi.max() + 1e-9, NB + 1)
    mid = (grid[:-1] + grid[1:]) / 2
    tau = d["turnover"].fillna(0).clip(0, 1).values
    close = np.log(d["close"].values)
    dist = np.zeros(NB)
    w90 = np.full(len(d), np.nan)
    pr = np.full(len(d), np.nan)
    for t in range(len(d)):
        a = max(0, np.searchsorted(grid, lo[t], "right") - 1)
        b = min(NB - 1, np.searchsorted(grid, hi[t], "right") - 1)
        add = np.zeros(NB)
        add[a:b + 1] = 1.0 / (b - a + 1)
        x = tau[t] if t else 1.0
        dist = dist * (1 - x) + add * x
        s = dist.sum()
        if s <= 0:
            continue
        c = np.cumsum(dist) / s
        p5, p95 = mid[np.searchsorted(c, 0.05)], mid[min(NB - 1, np.searchsorted(c, 0.95))]
        w90[t] = np.exp(p95 - p5) - 1
        pr[t] = dist[mid < close[t]].sum() / s
    return w90, pr


def one(fp):
    d0 = F.load_daily(fp)
    if d0 is None:
        return None
    code = d0["code"].iloc[0]
    d = d0.set_index("date")
    pc = d["close"].shift(1)
    r = d["ret"]
    vol = d["volume"]
    medv = vol.rolling(60, min_periods=40).median()
    f = pd.DataFrame(index=d.index)
    f["turn_sum60"] = d["turnover"].rolling(60, min_periods=40).sum()
    rng = (d["high"].rolling(60, min_periods=40).max() - d["low"].rolling(60, min_periods=40).min()) / \
        d["close"].rolling(60, min_periods=40).mean()
    f["absorb60"] = f["turn_sum60"] / rng.clip(lower=0.05)
    f["shake20"] = ((d["low"] / pc - 1 <= -0.04) & (d["close"] >= pc * 0.99)).astype(float).rolling(20, min_periods=15).sum()
    ma60 = d["close"].rolling(60, min_periods=40).mean()
    f["pullback_lv60"] = ((r <= -0.03) & (vol < 0.7 * medv) & (d["close"] > ma60)).astype(float).rolling(60, min_periods=40).sum()
    f["lshadow20"] = ((np.minimum(d["open"], d["close"]) - d["low"]) / pc).rolling(20, min_periods=15).mean()
    f["ushadow20"] = ((d["high"] - np.maximum(d["open"], d["close"])) / pc).rolling(20, min_periods=15).mean()
    f["amp20"] = ((d["high"] - d["low"]) / pc).rolling(20, min_periods=15).mean()
    f["osc60"] = r.abs().rolling(60, min_periods=40).sum() / (d["close"].pct_change(60).abs() + 0.02)
    near_high = d["close"] >= 0.85 * d["close"].rolling(120, min_periods=60).max()
    f["heavydown20"] = ((r <= -0.03) & (vol > 2 * medv) & near_high).astype(float).rolling(20, min_periods=15).sum()
    w90, pr = chips(d)
    f["chip_width90"], f["profit_ratio"] = w90, pr
    me = f.groupby(f.index.to_period("M")).tail(1).copy()
    me["month"] = me.index.to_period("M").astype(str)
    me["code"] = code
    return me.reset_index(drop=True).astype({c: "float32" for c in me.columns if c not in ("month", "code")})


def main():
    files = sorted(glob.glob(f"{F.R}/daily/*.parquet"))
    with Pool(2) as pool:
        out = [x for x in pool.imap_unordered(one, files, chunksize=20) if x is not None]
    t = pd.concat(out, ignore_index=True)
    t.to_parquet(OUT)
    print("tactics", t.shape)


if __name__ == "__main__":
    main()
