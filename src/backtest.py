"""Historical backtest. Each month t (2016-01..2022-12) every stock gets a score computed only from data up to t.
Ground truth = stock-months later named in a CSRC/bureau penalty decision as inside a manipulation window.

Scores
  size       : smaller float cap = higher score (naive comparator)
  heuristic  : equal-weight rank composite of classic 庄股 traits, no training
  lgbm_asof  : LightGBM retrained each January on labels *published before that date* (realistic)
  lgbm_cv    : LightGBM, 5-fold CV grouped by stock (uses future labels; an upper bound, not deployable)
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

I = f"{REPO}/data/interim"
O = f"{REPO}/results"
FEATS = ["r20", "r60", "r120", "xr60", "r2_60", "ivol60", "turn20", "turn_ratio", "amihud60", "lu20", "lu60",
         "close_high20", "on_mean20", "smooth60", "ac1_60", "pv_corr60", "dd120", "log_fmcap", "log_price",
         "hold_chg", "hold_chg_prev", "hold_dec_streak", "n_lhb_3m", "lhb_net_3m"]
TEST = ("2016-01", "2022-12")
KS = (50, 100, 200)
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_child_samples=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=7)


def load():
    p = pd.read_parquet(f"{I}/panel.parquet")
    p = p[(p["age"] >= 120) & (p["n_days_m"] >= 10) & (p["month"] >= "2014-07") & (p["month"] <= "2023-12")].copy()
    ranks = p.groupby("month")[FEATS].rank(pct=True)
    for c in FEATS:
        p["q_" + c] = ranks[c].fillna(0.5).astype("float32")
    return p.reset_index(drop=True)


def heuristic(p):
    parts = [1 - p["q_log_fmcap"], 1 - p["q_r2_60"], p["q_ac1_60"], p["q_smooth60"], p["q_lu60"], p["q_n_lhb_3m"],
             1 - p["q_hold_chg"], p["q_close_high20"]]
    return sum(parts) / len(parts)


def lgbm_asof(p):
    q = ["q_" + c for c in FEATS]
    score = pd.Series(np.nan, index=p.index)
    imp = {}
    for year in range(int(TEST[0][:4]), int(TEST[1][:4]) + 1):
        cut = f"{year}-01-01"
        tr = p[p["month"] < f"{year}-01"]
        ytr = (tr["known"].notna() & (tr["known"] < cut)).astype(int)
        te = p[(p["month"] >= f"{year}-01") & (p["month"] <= f"{year}-12")]
        if ytr.sum() < 20:
            continue
        w = np.where(ytr == 1, (len(ytr) - ytr.sum()) / ytr.sum(), 1.0)
        m = lgb.train(PARAMS, lgb.Dataset(tr[q], ytr, weight=w), num_boost_round=300)
        score.loc[te.index] = m.predict(te[q])
        imp[year] = dict(zip(FEATS, m.feature_importance("gain").round(1).tolist()))
        print("asof", year, "train pos", int(ytr.sum()), flush=True)
    return score, imp


def lgbm_cv(p):
    q = ["q_" + c for c in FEATS]
    score = pd.Series(np.nan, index=p.index)
    for trn, tst in GroupKFold(5).split(p, p["y"], groups=p["code"]):
        tr = p.iloc[trn]
        w = np.where(tr["y"] == 1, (len(tr) - tr["y"].sum()) / max(tr["y"].sum(), 1), 1.0)
        m = lgb.train(PARAMS, lgb.Dataset(tr[q], tr["y"], weight=w), num_boost_round=300)
        score.iloc[tst] = m.predict(p.iloc[tst][q])
    return score


def evaluate(p, col, ycol="y"):
    rows = []
    t = p[(p["month"] >= TEST[0]) & (p["month"] <= TEST[1])]
    if ycol != "y":  # robustness: drop positives whose label is low quality instead of calling them negatives
        t = t[~((t["y"] == 1) & (t[ycol] == 0))].copy()
        t["y"] = t[ycol].astype(int)
    for mth, g in t.groupby("month"):
        g = g.dropna(subset=[col])
        if len(g) < int(os.environ.get("MIN_N", "500")):
            continue
        g = g.sort_values(col, ascending=False)
        r = {"month": mth, "n": len(g), "pos": int(g["y"].sum()), "base": g["y"].mean()}
        for k in KS:
            r[f"p@{k}"] = g["y"].iloc[:k].mean()
        r["recall@100"] = g["y"].iloc[:100].sum() / max(g["y"].sum(), 1)
        r["auc"] = roc_auc_score(g["y"], g[col]) if 0 < g["y"].sum() < len(g) else np.nan
        top = g.iloc[:100]
        r["top_fwd3_ex"] = top["fwd3"].mean() - g["fwd3"].mean()
        r["top_crash"] = (top["fwd_min3"] < -0.3).mean()
        r["all_crash"] = (g["fwd_min3"] < -0.3).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def detection(p, col, k=100):
    """For each labelled stock-episode in the test period: was it ever in the top-k during its window, and how soon?"""
    t = p[(p["month"] >= TEST[0]) & (p["month"] <= TEST[1])].copy()
    t["rank"] = t.groupby("month")[col].rank(ascending=False, method="first")
    pos = t[t["y"] == 1].sort_values(["code", "month"])
    pos["mi"] = pos["month"].str[:4].astype(int) * 12 + pos["month"].str[5:7].astype(int)
    pos["ep"] = pos.groupby("code")["mi"].transform(lambda s: (s.diff() != 1).cumsum())
    out = []
    for (code, ep), g in pos.groupby(["code", "ep"]):
        hit = g[g["rank"] <= k]
        months = pd.PeriodIndex(g["month"], freq="M")
        out.append({"code": code, "start": str(months[0]), "len_m": len(g), "hit": len(hit) > 0,
                    "months_to_hit": (pd.Period(hit["month"].iloc[0], "M") - months[0]).n if len(hit) else None,
                    "known": g["known"].iloc[0]})
    return pd.DataFrame(out)


def main():
    p = load()
    p["s_size"] = 1 - p["q_log_fmcap"]
    p["s_heuristic"] = heuristic(p)
    p["s_lgbm_asof"], imp = lgbm_asof(p)
    p["s_lgbm_cv"] = lgbm_cv(p)
    summary, by_year = {}, {}
    scores = ("s_size", "s_heuristic", "s_lgbm_asof", "s_lgbm_cv")
    evs = {s: evaluate(p, s) for s in scores}
    common = sorted(set.intersection(*[set(e["month"]) for e in evs.values()]))  # same months for every score
    p = p[p["month"].isin(common) | (p["month"] < TEST[0]) | (p["month"] > TEST[1])]
    for s in scores:
        ev = evs[s][evs[s]["month"].isin(common)].copy()
        ev.to_csv(f"{O}/backtest_{s[2:]}_monthly.csv", index=False)
        det = detection(p, s)
        summary[s[2:]] = {
            "months": len(ev), "avg_universe": round(ev["n"].mean()), "avg_pos_per_month": round(ev["pos"].mean(), 1),
            "base_rate": round(ev["base"].mean(), 5), **{f"p@{k}": round(ev[f"p@{k}"].mean(), 4) for k in KS},
            "lift@100": round(ev["p@100"].mean() / ev["base"].mean(), 1), "recall@100": round(ev["recall@100"].mean(), 3),
            "auc": round(ev["auc"].mean(), 3), "top100_fwd3_excess": round(ev["top_fwd3_ex"].mean(), 4),
            "top100_crash3m": round(ev["top_crash"].mean(), 4), "universe_crash3m": round(ev["all_crash"].mean(), 4),
            "episodes": len(det), "episodes_hit_top100": round(det["hit"].mean(), 3),
            "median_months_to_hit": float(det["months_to_hit"].median()) if det["hit"].any() else None,
        }
        ev["year"] = ev["month"].str[:4]
        by_year[s[2:]] = ev.groupby("year").agg(base=("base", "mean"), p100=("p@100", "mean"), auc=("auc", "mean"),
                                                pos=("pos", "mean")).round(4).reset_index().to_dict("records")
    robust = {}
    for s in ("s_size", "s_heuristic", "s_lgbm_asof"):
        ev = evaluate(p, s, "y_hq")
        robust[s[2:]] = {"base_rate": round(ev["base"].mean(), 5), "p@100": round(ev["p@100"].mean(), 4),
                         "lift@100": round(ev["p@100"].mean() / ev["base"].mean(), 1), "auc": round(ev["auc"].mean(), 3)}
    summary["robust_hq_labels"] = robust
    # what actually happens to manipulated stock-months afterwards (the cost of 跟庄)
    t = p[(p["month"] >= TEST[0]) & (p["month"] <= TEST[1])]
    after = {"labelled_fwd3_mean": round(t.loc[t.y == 1, "fwd3"].mean(), 4), "all_fwd3_mean": round(t["fwd3"].mean(), 4),
             "labelled_crash3m": round((t.loc[t.y == 1, "fwd_min3"] < -0.3).mean(), 4),
             "all_crash3m": round((t["fwd_min3"] < -0.3).mean(), 4)}
    json.dump({"summary": summary, "by_year": by_year, "labelled_outcomes": after, "importance_asof": imp},
              open(f"{O}/backtest_results.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(after)


if __name__ == "__main__":
    main()
