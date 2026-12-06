"""Monthly limit-up / limit-down counts per stock, plus forward indicators (next 1 and next 3 months).
Limits: 10% main board, 20% ChiNext (from 2020-08-24) and STAR, ~5% for ST-like stocks (inferred from trading range).
A limit-up day closes at the day's high with return >= limit - 0.4pp; limit-down mirrors it at the day's low.
Output: data/interim/limit_events.parquet
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import features as F  # noqa: E402

OUT = f"{REPO}/data/interim/limit_events.parquet"


def one(fp):
    df = F.load_daily(fp)
    if df is None:
        return None
    code = df["code"].iloc[0]
    d = df.set_index("date")
    r = d["ret"]
    lim = np.array([F.limit_of(code, x) for x in d.index])
    st_like = r.abs().rolling(60, min_periods=40).max().shift(1) < 0.053
    eff = np.where(st_like, 0.05, lim)
    lu = (d["close"] >= d["high"] * 0.9995) & (r >= eff - 0.004)
    ld = (d["close"] <= d["low"] * 1.0005) & (r <= -(eff - 0.004))
    m = pd.DataFrame({"lu": lu.astype(int), "ld": ld.astype(int)}, index=d.index)
    g = m.groupby(m.index.to_period("M")).sum()
    g.index = g.index.astype(str)
    g = g.rename(columns={"lu": "lu_m", "ld": "ld_m"})
    for h in (1, 3):
        nxt_u = sum(g["lu_m"].shift(-k) for k in range(1, h + 1))
        nxt_d = sum(g["ld_m"].shift(-k) for k in range(1, h + 1))
        g[f"any_lu_next{h}"] = (nxt_u > 0).astype(float).where(nxt_u.notna())
        g[f"any_ld_next{h}"] = (nxt_d > 0).astype(float).where(nxt_d.notna())
    g["code"] = code
    return g.reset_index(names="month")


def main():
    out = [x for x in (one(fp) for fp in sorted(glob.glob(f"{F.R}/daily/*.parquet"))) if x is not None]
    ev = pd.concat(out, ignore_index=True)
    ev.to_parquet(OUT)
    print("rows", len(ev), "| any limit-up next 1m (2016-22):",
          round(ev[(ev.month >= "2016-01") & (ev.month <= "2022-12")]["any_lu_next1"].mean(), 4))


if __name__ == "__main__":
    main()
