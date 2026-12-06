"""Backtest v4: add the '庄家手法' features (换筹码/洗盘/震荡/拉升/出货 proxies from daily bars).

Feature sets (env FEATSET):
  all     base price/volume + holder/龙虎榜 + control/motive + tactics
  manual  same but WITHOUT the 'smooth trend' shape features (R², return autocorrelation, smoothness),
          which also describe takeover-offer / restructuring stocks
  tact    tactics only + size/price
As-of scoring for test years 2016..2026 (train on months before the year, labels = cases published before the year).
Case-grouped 5-fold CV on 2007-07..2023-12 as a second view. Labels: LLM phase-level labels.
Outputs: data/out/backtest_v4_<set>.json, data/interim/scores_v4_<set>.parquet
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
import backtest as B  # noqa: E402
import backtest_v2 as V  # noqa: E402

os.environ.setdefault("MANIP_LABELS", LABELS)

I, O = B.I, B.O
BASE = list(B.FEATS)
CTRL = V.CTRL_FEATS
TACT = ["turn_sum60", "absorb60", "shake20", "pullback_lv60", "lshadow20", "ushadow20", "amp20", "osc60",
        "heavydown20", "chip_width90", "profit_ratio", "flatvol20", "zhaban20", "gapfade20", "closehigh20x",
        "lu_streak60", "vspike20", "ld60", "relturn20"]
SHAPE = ["r2_60", "smooth60", "ac1_60"]
SETS = {"all": BASE + CTRL + TACT,
        "manual": [f for f in BASE if f not in SHAPE] + CTRL + TACT,
        "tact": TACT + ["log_fmcap", "log_price"],
        "base_tact": BASE + TACT,
        "manual_noctrl": [f for f in BASE if f not in SHAPE] + TACT,
        "base": BASE}
FEATSET = os.environ.get("FEATSET", "manual")
FEATS = SETS[FEATSET]
PANEL = f"{I}/panel_llm_tact.parquet"
LAST = os.environ.get("LAST_MONTH", "2026-10")


def build_panel():
    p = pd.read_parquet(f"{I}/panel_llm_ctrl.parquet")
    t1 = pd.read_parquet(f"{I}/tactics_monthly.parquet")
    t2 = pd.read_parquet(f"{I}/tactics2_monthly.parquet")
    p = p.merge(t1, on=["code", "month"], how="left").merge(t2, on=["code", "month"], how="left")
    p.to_parquet(PANEL)
    print("panel", p.shape, flush=True)


def load():
    p = pd.read_parquet(PANEL)
    p = p[(p["age"] >= 120) & (p["month"] >= V.START) & (p["month"] <= LAST)]
    p = p[(p["n_days_m"] >= 10)].copy()
    ranks = p.groupby("month")[FEATS].rank(pct=True)
    for c in FEATS:
        p["q_" + c] = ranks[c].fillna(0.5).astype("float32")
    if "q_log_fmcap" not in p:
        p["q_log_fmcap"] = p.groupby("month")["log_fmcap"].rank(pct=True).astype("float32")
    return p.reset_index(drop=True)


def main():
    if not os.path.exists(PANEL) or os.environ.get("REBUILD") == "1":
        build_panel()
    p = load()
    q = ["q_" + c for c in FEATS]
    s = pd.Series(np.nan, index=p.index)
    imp, npos = {}, {}
    for y in range(2016, int(LAST[:4]) + 1):
        t0 = time.time()
        te = p[(p["month"] >= f"{y}-01") & (p["month"] <= f"{y}-12")]
        tr = p[p["month"] < f"{y}-01"]
        ya = (tr["known"].notna() & (tr["known"] < f"{y}-01-01")).astype(int)
        m = V.fit(tr[q], ya)
        s.loc[te.index] = m.predict(te[q])
        imp[y] = dict(zip(FEATS, m.feature_importance("gain").round(1).tolist()))
        npos[y] = int(ya.sum())
        print(FEATSET, y, "pos", npos[y], f"{time.time() - t0:.0f}s", flush=True)
    p["s_asof"] = s
    cvp = p[p["month"] <= "2023-12"]
    s_cv = pd.Series(np.nan, index=cvp.index)
    groups = V.case_groups(cvp)
    for trn, tst in GroupKFold(5).split(cvp, cvp["y"], groups=groups):
        s_cv.iloc[tst] = V.fit(cvp.iloc[trn][q], cvp.iloc[trn]["y"]).predict(cvp.iloc[tst][q])
    p["s_cv_case"] = s_cv
    out = {"featset": FEATSET, "features": FEATS, "train_pos": npos, "results": {}}
    for wname, (lo, hi) in V.WINDOWS.items():
        out["results"][wname] = {c[2:]: V.metrics(p, c, lo, hi) for c in ("s_asof", "s_cv_case")}
    gain = pd.DataFrame(imp).mean(axis=1).sort_values(ascending=False)
    out["mean_gain_share"] = (gain / gain.sum()).round(4).head(25).to_dict()
    p[["code", "month", "y", "s_asof", "s_cv_case", "fwd1", "fwd3", "fwd_min3", "q_log_fmcap"]].to_parquet(
        f"{I}/scores_v4_{FEATSET}.parquet")
    json.dump(out, open(f"{O}/backtest_v4_{FEATSET}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["results"], ensure_ascii=False, indent=1))
    print(gain.head(15).round(0).to_string())


if __name__ == "__main__":
    main()
