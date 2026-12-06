"""Robustness of the detection result (v5 review, 2026-11).

1. Case-cluster bootstrap: positives come in cases that span many stock-months; resample clusters of stocks linked
   by shared penalty decisions (LLM labels), not months.
2. Every variant that was tried, on a selection window (2016-2018) and two later windows (2019-2020, 2021-2022).
3. Event confound: stock-months after a long trading suspension (>=5 consecutive missed trading days in the last
   120) or with one-price limit-up days (一字板) in the last 20 days -- typical of restructuring/takeover news.
4. Label lag: years from the end of the manipulation window to publication of the decision; implied completeness.
5. Lift by year.
Outputs: data/out/robustness_v5.json
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json

import numpy as np
import pandas as pd

I = f"{REPO}/data/interim"
O = f"{REPO}/results"
W = f"{I}/wide"
K = 100
SINGLE = ["base", "base_tact", "tact", "manual", "manual_noctrl", "all"]
ENSEMBLES = {"ens_bt_t_b(已选)": ["base_tact", "tact", "base"], "ens_bt": ["base_tact"], "ens_bt_t": ["base_tact", "tact"],
             "ens_bt_b": ["base_tact", "base"], "ens_b_t": ["base", "tact"]}
WINDOWS = {"2016-2018": ("2016-01", "2018-12"), "2019-2020": ("2019-01", "2020-12"), "2021-2022": ("2021-01", "2022-12"),
           "2016-2020": ("2016-01", "2020-12"), "2016-2022": ("2016-01", "2022-12")}
rng = np.random.default_rng(11)


def clusters():
    lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
    lab["code"] = lab["code"].str.zfill(6)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, g in lab.groupby("doc_id"):
        cs = list(g["code"].unique())
        find(cs[0])
        for c in cs[1:]:
            parent[find(c)] = find(cs[0])
    return {c: find(c) for c in list(parent)}


def load_scores():
    s = None
    for k in SINGLE:
        t = pd.read_parquet(f"{I}/scores_v4_{k}.parquet")[["code", "month", "y", "s_asof", "q_log_fmcap", "fwd_min3"]]
        t = t.rename(columns={"s_asof": "s_" + k})
        s = t if s is None else s.merge(t[["code", "month", "s_" + k]], on=["code", "month"])
    s = s[(s["month"] >= "2016-01") & (s["month"] <= "2022-12")].dropna(subset=["s_" + k for k in SINGLE]).copy()
    pr = {k: s.groupby("month")["s_" + k].rank(pct=True) for k in SINGLE}
    for name, comps in ENSEMBLES.items():
        s[name] = sum(pr[k] for k in comps) / len(comps)
    return s


def lift_cluster(s, col, lo, hi, cl, k=K, neutral=False, nboot=2000):
    t = s[(s["month"] >= lo) & (s["month"] <= hi)].dropna(subset=[col]).copy()
    if neutral:
        t["dec"] = (t["q_log_fmcap"] * 10).clip(0, 9.999).astype(int)
        t["rk"] = t.groupby(["month", "dec"])[col].rank(pct=True)
    else:
        t["rk"] = t[col]
    t["top"] = t.groupby("month")["rk"].rank(ascending=False, method="first") <= k
    n_m = t.groupby("month")["code"].transform("size")
    pos = t[t["y"] == 1].copy()
    pos["e"] = k / n_m[pos.index]
    pos["h"] = pos["top"].astype(float)
    pos["cl"] = pos["code"].map(cl).fillna(pos["code"])
    g = pos.groupby("cl")[["h", "e"]].sum()
    H, E = g["h"].values, g["e"].values
    point = H.sum() / E.sum()
    idx = rng.integers(0, len(g), (nboot, len(g)))
    bs = H[idx].sum(1) / E[idx].sum(1)
    crash_top = (t.loc[t["top"], "fwd_min3"] < -0.3).mean()
    crash_all = (t["fwd_min3"] < -0.3).mean()
    return {"lift": round(float(point), 2), "ci95_cluster": [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
            "hits": int(H.sum()), "expected": round(float(E.sum()), 1), "n_clusters": int(len(g)),
            "crash_ratio": round(float(crash_top / crash_all), 2)}


def event_flags():
    dates = pd.DatetimeIndex(np.load(f"{W}/dates.npy"))
    codes = np.load(f"{W}/codes.npy")
    close = np.load(f"{W}/close.npy")
    hi, lo = np.load(f"{W}/high.npy"), np.load(f"{W}/low.npy")
    lu = np.load(f"{W}/lu.npy").astype("float32")
    traded = ~np.isnan(close)
    first = np.argmax(traded, axis=0)
    listed = np.arange(len(dates))[:, None] >= first[None, :]
    gap = (~traded) & listed
    # length of the current run of missed days, then the max run over the last 120 trading days
    run = np.zeros_like(gap, dtype=np.int32)
    for i in range(1, len(dates)):
        run[i] = np.where(gap[i], run[i - 1] + 1, 0)
    maxrun = pd.DataFrame(run, index=dates).rolling(120, min_periods=1).max()
    yizi = pd.DataFrame(((hi == lo) & (lu == 1)).astype("float32"), index=dates).rolling(20, min_periods=1).sum()
    me_idx = pd.Series(np.arange(len(dates)), index=dates).groupby(dates.to_period("M")).max()
    rows = []
    for per, i in me_idx.items():
        rows.append(pd.DataFrame({"code": codes, "month": str(per), "susp_run120": maxrun.values[i],
                                  "yizi20": yizi.values[i]}))
    f = pd.concat(rows, ignore_index=True)
    f["event_flag"] = (f["susp_run120"] >= 5) | (f["yizi20"] >= 2)
    return f


def label_lag():
    lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
    lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["end", "published"])
    case = lab.groupby("doc_id").agg(end=("end", "max"), pub=("published", "first"))
    case["end"], case["pub"] = pd.to_datetime(case["end"]), pd.to_datetime(case["pub"])
    case["lag_y"] = (case["pub"] - case["end"]).dt.days / 365.25
    case["end_year"] = case["end"].dt.year
    old = case[case["end_year"] <= 2014]  # had >= 11 years to be published by 2026
    q = old["lag_y"].quantile([0.25, 0.5, 0.75, 0.9]).round(2).to_dict()
    F = lambda x: float((old["lag_y"] <= x).mean())  # noqa: E731
    asof = pd.Timestamp("2026-11-01")
    compl = {str(y): round(F((asof - pd.Timestamp(f"{y}-07-01")).days / 365.25), 3) for y in range(2014, 2026)}
    by_end = case.groupby("end_year").size().to_dict()
    return {"n_cases": int(len(case)), "lag_quantiles_years_cases_ending_<=2014": q,
            "implied_completeness_by_window_year": compl, "cases_by_end_year": {int(k): int(v) for k, v in by_end.items()},
            "median_lag_by_pub_year": case.groupby(case["pub"].dt.year)["lag_y"].median().round(2).to_dict()}


def main():
    cl = clusters()
    s = load_scores()
    out = {"k": K, "variants": {}, "by_year": {}, "event": {}, "label_lag": label_lag()}
    cols = ["s_" + k for k in SINGLE] + list(ENSEMBLES)
    for c in cols:
        out["variants"][c] = {w: lift_cluster(s, c, lo, hi, cl) for w, (lo, hi) in WINDOWS.items()}
        out["variants"][c]["2016-2020_size_neutral"] = lift_cluster(s, c, "2016-01", "2020-12", cl, neutral=True)
    sel = max(cols, key=lambda c: out["variants"][c]["2016-2018"]["lift"])
    out["selection_check"] = {"best_on_2016_2018": sel,
                              "its_2019_2020": out["variants"][sel]["2019-2020"],
                              "chosen_ens_2019_2020": out["variants"]["ens_bt_t_b(已选)"]["2019-2020"],
                              "median_variant_2019_2020": float(np.median([out["variants"][c]["2019-2020"]["lift"] for c in cols]))}
    for y in range(2016, 2023):
        out["by_year"][y] = lift_cluster(s, "ens_bt_t_b(已选)", f"{y}-01", f"{y}-12", cl)
    ev = event_flags()
    s2 = s.merge(ev, on=["code", "month"], how="left")
    s2["event_flag"] = s2["event_flag"].fillna(False)
    t = s2[(s2["month"] >= "2016-01") & (s2["month"] <= "2020-12")].copy()
    t["top"] = t.groupby("month")["ens_bt_t_b(已选)"].rank(ascending=False, method="first") <= K
    out["event"]["share_flagged_top100"] = round(float(t.loc[t["top"], "event_flag"].mean()), 3)
    out["event"]["share_flagged_all"] = round(float(t["event_flag"].mean()), 3)
    out["event"]["share_flagged_positive_months"] = round(float(t.loc[t["y"] == 1, "event_flag"].mean()), 3)
    out["event"]["base_rate_flagged"] = round(float(t.loc[t["event_flag"], "y"].mean()), 4)
    out["event"]["base_rate_unflagged"] = round(float(t.loc[~t["event_flag"], "y"].mean()), 4)
    clean = s2[~s2["event_flag"]]
    out["event"]["lift_excluding_flagged_2016_2020"] = lift_cluster(clean, "ens_bt_t_b(已选)", "2016-01", "2020-12", cl)
    out["event"]["lift_excluding_flagged_2016_2022"] = lift_cluster(clean, "ens_bt_t_b(已选)", "2016-01", "2022-12", cl)
    ev.to_parquet(f"{I}/event_flags_monthly.parquet")
    json.dump(out, open(f"{O}/robustness_v5.json", "w"), ensure_ascii=False, indent=1, default=float)
    tab = pd.DataFrame({c: {w: f"{v['lift']} [{v['ci95_cluster'][0]},{v['ci95_cluster'][1]}]"
                            for w, v in out["variants"][c].items()} for c in cols}).T
    print(tab.to_string())
    print(json.dumps({k: out[k] for k in ("selection_check", "event", "label_lag")}, ensure_ascii=False, indent=1))
    print(pd.DataFrame(out["by_year"]).T[["lift", "ci95_cluster", "hits", "expected", "n_clusters"]].to_string())


if __name__ == "__main__":
    main()
