"""Backtest v2.
Changes vs v1:
  * training history from 2007 (more labelled episodes known before the test period)
  * CV grouped by *case clusters* (stocks manipulated together by the same parties stay in one fold)
  * size-neutral lift: rank within float-cap deciles, so "just pick small caps" is not credited to the model
  * results for the mature window 2016-2020 (labels mostly complete) and the full window 2016-2022
  * episode-split model (all earlier episodes, 6-month embargo) to separate label lag from pattern drift
Ground truth labels: data/out/manip_labels.csv (or MANIP_LABELS env var for an alternative label file).
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
import backtest as B  # noqa: E402

I, O = B.I, B.O
CTRL_FEATS = ["t10_person_n", "t10_person_new", "t10_person_multi", "t10_newperson_multi", "pledge_ratio",
              "pledge_chg6m", "unlock_next3m", "placement_12m", "lockup_end_6m"]
if os.environ.get("CTRL") == "1":
    B.FEATS = B.FEATS + CTRL_FEATS
START = os.environ.get("START_MONTH", "2007-07")
WINDOWS = {"mature_2016_2020": ("2016-01", "2020-12"), "full_2016_2022": ("2016-01", "2022-12")}
TAG = os.environ.get("TAG", "v2")


def load():
    p = pd.read_parquet(os.environ.get("PANEL_IN", f"{I}/panel.parquet"))
    p = p[(p["age"] >= 120) & (p["n_days_m"] >= 10) & (p["month"] >= START) & (p["month"] <= "2023-12")].copy()
    ranks = p.groupby("month")[B.FEATS].rank(pct=True)
    for c in B.FEATS:
        p["q_" + c] = ranks[c].fillna(0.5).astype("float32")
    return p.reset_index(drop=True)


def case_groups(p):
    lab = pd.read_csv(os.environ.get("MANIP_LABELS", f"{O}/manip_labels.csv"), dtype={"code": str, "doc_id": str})
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, g in lab.groupby("doc_id"):
        cs = list(g["code"].str.zfill(6).unique())
        for c in cs[1:]:
            parent[find(c)] = find(cs[0])
    return p["code"].map(lambda c: find(c) if c in parent else c)


def fit(tr_x, tr_y):
    w = np.where(tr_y == 1, (len(tr_y) - tr_y.sum()) / max(tr_y.sum(), 1), 1.0)
    return lgb.train(B.PARAMS, lgb.Dataset(tr_x, tr_y, weight=w), num_boost_round=300)


def models(p):
    q = ["q_" + c for c in B.FEATS]
    s_asof = pd.Series(np.nan, index=p.index)
    s_epi = pd.Series(np.nan, index=p.index)
    n_pos = {}
    for y in range(2016, 2023):
        te = p[(p["month"] >= f"{y}-01") & (p["month"] <= f"{y}-12")]
        tr = p[p["month"] < f"{y}-01"]
        ya = (tr["known"].notna() & (tr["known"] < f"{y}-01-01")).astype(int)
        s_asof.loc[te.index] = fit(tr[q], ya).predict(te[q])
        tr_e = p[p["month"] <= f"{y - 1}-06"]
        s_epi.loc[te.index] = fit(tr_e[q], tr_e["y"]).predict(te[q])
        n_pos[y] = {"asof_known_pos": int(ya.sum()), "episode_pos": int(tr_e["y"].sum())}
        print(y, n_pos[y], flush=True)
    s_cv = pd.Series(np.nan, index=p.index)
    groups = case_groups(p)
    for trn, tst in GroupKFold(5).split(p, p["y"], groups=groups):
        s_cv.iloc[tst] = fit(p.iloc[trn][q], p.iloc[trn]["y"]).predict(p.iloc[tst][q])
    return s_asof, s_epi, s_cv, n_pos


def metrics(p, col, lo, hi, k=100):
    t = p[(p["month"] >= lo) & (p["month"] <= hi)].dropna(subset=[col]).copy()
    t["dec"] = (t["q_log_fmcap"] * 10).clip(0, 9.999).astype(int)
    t["nscore"] = t.groupby(["month", "dec"])[col].rank(pct=True)
    hits = hits_n = exp = 0.0
    aucs, crash, allc, hit_m, exp_m = [], [], [], [], []
    for _, g in t.groupby("month"):
        top = g.nlargest(k, col)
        topn = g.nlargest(k, "nscore")
        hits += top["y"].sum()
        hits_n += topn["y"].sum()
        exp += g["y"].mean() * k
        hit_m.append(top["y"].sum())
        exp_m.append(g["y"].mean() * k)
        if 0 < g["y"].sum() < len(g):
            aucs.append(roc_auc_score(g["y"], g[col]))
        crash.append((top["fwd_min3"] < -0.3).mean())
        allc.append((g["fwd_min3"] < -0.3).mean())
    hit_m, exp_m = np.array(hit_m), np.array(exp_m)
    rng = np.random.default_rng(0)
    bs = [hit_m[i].sum() / exp_m[i].sum() for i in (rng.integers(0, len(hit_m), len(hit_m)) for _ in range(2000))]
    return {"lift": round(hits / exp, 2), "lift_ci95": [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
            "size_neutral_lift": round(hits_n / exp, 2), "auc": round(float(np.mean(aucs)), 3),
            "crash_ratio": round(float(np.mean(crash) / np.mean(allc)), 2), "months": int(t["month"].nunique()),
            "pos_stock_months": int(t["y"].sum())}


def main():
    p = load()
    p["s_size"] = 1 - p["q_log_fmcap"]
    p["s_heuristic"] = B.heuristic(p)
    p["s_asof"], p["s_episode"], p["s_cv_case"], n_pos = models(p)
    out = {"start_month": START, "train_positives": n_pos, "results": {}}
    for wname, (lo, hi) in WINDOWS.items():
        out["results"][wname] = {s[2:]: metrics(p, s, lo, hi) for s in
                                 ("s_size", "s_heuristic", "s_asof", "s_episode", "s_cv_case")}
    p[["code", "month", "y", "s_size", "s_heuristic", "s_asof", "s_episode", "s_cv_case", "fwd3", "fwd_min3",
       "q_log_fmcap"]].to_parquet(f"{I}/scores_{TAG}.parquet")
    json.dump(out, open(f"{O}/backtest_{TAG}.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["results"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
