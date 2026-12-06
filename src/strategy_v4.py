"""Can the '庄股' idea be traded in an implementable (long-only) way?

Formation at month-end t, hold month t+1 (fwd1), equal weight, 2016-01..last month with a known fwd1.
Universes (by float cap each month, eligible = listed >=120 trading days, >=10 trading days in the month):
  mid  = rank 801-1800 (CSI-1000-like band)   small = rank 1801-3800 (CSI-2000-like band)   all
Signals (all out-of-sample or rule-based, no fitting on returns):
  manip   as-of manipulation-resemblance score (models trained only on cases published before the year)
  吸筹 洗盘 震荡 拉升 出货 对倒   a-priori 手法 scores = mean within-month percentile of their proxies
Tests:
  overlay   band EW excluding the top 10% (or 5%) of the band by a signal  -> excess vs band EW
  sort      top / bottom decile of the band by a signal -> excess vs band EW
Costs: 0.35% per round trip on traded weight. Also: share of holdings hitting limit-down next month.
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os

import numpy as np
import pandas as pd

I = f"{REPO}/data/interim"
O = f"{REPO}/results"
RT = 0.0035
PHASES = {  # profiles checked against the phases in penalty decisions (validate_tactics.py), same as the list
    "拉升": [("r20", 1), ("amp20", 1), ("relturn20", 1), ("lshadow20", 1)],
    "出货": [("heavydown20", 1), ("ushadow20", 1), ("ld60", 1), ("relturn20", 1), ("r20", -1)],
    "护盘": [("lshadow20", 1), ("shake20", 1), ("flatvol20", 1)],
    "封板": [("lu20", 1), ("closehigh20x", 1), ("lu_streak60", 1)],
    "教科书吸筹": [("absorb60", 1), ("chip_width90", -1), ("hold_chg", -1)],  # not supported by the decisions
}


def phase_scores(p):
    cols = sorted({f for v in PHASES.values() for f, _ in v})
    q = p.groupby("month")[cols].rank(pct=True)
    for ph, comps in PHASES.items():
        p[ph] = sum((q[f] if d > 0 else 1 - q[f]).fillna(0.5) for f, d in comps) / len(comps)
    return p


def load(score_path):
    p = pd.read_parquet(f"{I}/panel_llm_tact.parquet")
    p = p[(p["age"] >= 120) & (p["n_days_m"] >= 10)].copy()
    p = phase_scores(p)
    s = pd.read_parquet(score_path)[["code", "month", "score"]]
    p = p.merge(s, on=["code", "month"], how="left")
    ev = pd.read_parquet(f"{I}/limit_events.parquet")[["code", "month", "any_ld_next1", "any_lu_next1"]]
    p = p.merge(ev, on=["code", "month"], how="left")
    p = p[(p["month"] >= "2016-01")].dropna(subset=["fwd1", "score"])
    p["size_rank"] = p.groupby("month")["log_fmcap"].rank(ascending=False, method="first")
    return p


def band(p, name):
    if name == "mid":
        return p[(p["size_rank"] > 800) & (p["size_rank"] <= 1800)]
    if name == "small":
        return p[(p["size_rank"] > 1800) & (p["size_rank"] <= 3800)]
    return p


def stats(x):
    x = pd.Series(x).dropna()
    ann = x.mean() * 12
    te = x.std() * np.sqrt(12)
    cum = (1 + x).cumprod()
    return {"ann_excess": round(float(ann), 4), "te": round(float(te), 4), "ir": round(float(ann / te), 2) if te else None,
            "t": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if x.std() else None,
            "pct_months_pos": round(float((x > 0).mean()), 3), "max_dd_excess": round(float((cum / cum.cummax() - 1).min()), 4),
            "months": int(len(x))}


def overlay(g_all, sig, frac):
    rows, prev = [], set()
    for m, g in g_all.groupby("month"):
        k = max(1, int(round(len(g) * frac)))
        excl = set(g.nlargest(k, sig)["code"])
        keep = g[~g["code"].isin(excl)]
        changed = len(excl ^ prev) if prev else k
        prev = excl
        rows.append({"month": m, "ex": keep["fwd1"].mean() - g["fwd1"].mean() - changed / len(g) * RT,
                     "excl_ret": g[g["code"].isin(excl)]["fwd1"].mean() - g["fwd1"].mean(),
                     "ld_keep": keep["any_ld_next1"].mean(), "ld_excl": g[g["code"].isin(excl)]["any_ld_next1"].mean(),
                     "ld_band": g["any_ld_next1"].mean()})
    return pd.DataFrame(rows)


def sort(g_all, sig, top=True):
    rows, prev = [], set()
    for m, g in g_all.groupby("month"):
        k = max(1, len(g) // 10)
        pick = g.nlargest(k, sig) if top else g.nsmallest(k, sig)
        cur = set(pick["code"])
        to = 1 - len(cur & prev) / k if prev else 1.0
        prev = cur
        rows.append({"month": m, "ex": pick["fwd1"].mean() - g["fwd1"].mean() - to * RT})
    return pd.DataFrame(rows)


def main():
    score_path = os.environ.get("SCORE", f"{I}/score_final_asof.parquet")
    p = load(score_path)
    sigs = ["score"] + list(PHASES)
    res = {"period": f"{p['month'].min()}..{p['month'].max()} formation months", "cost_round_trip": RT,
           "overlay": {}, "sort_top": {}, "sort_bottom": {}, "by_year": {}, "split": {}}
    for b in ("mid", "small", "all"):
        g = band(p, b)
        for sig in sigs:
            for frac in (0.1,):
                o = overlay(g, sig, frac)
                key = f"{b}|{sig}|ex{int(frac * 100)}%"
                res["overlay"][key] = stats(o["ex"]) | {
                    "excluded_vs_band_ann": round(float(o["excl_ret"].mean() * 12), 4),
                    "limit_down_next_month": {"kept": round(float(o["ld_keep"].mean()), 4),
                                              "excluded": round(float(o["ld_excl"].mean()), 4),
                                              "band": round(float(o["ld_band"].mean()), 4)}}
                if sig == "score":
                    o["year"] = o["month"].str[:4]
                    res["by_year"][key] = o.groupby("year")["ex"].sum().round(4).to_dict()
                    res["split"][key] = {"2016-2020": stats(o[o["month"] <= "2020-12"]["ex"]),
                                         "2021-2026": stats(o[o["month"] >= "2021-01"]["ex"])}
            res["sort_top"][f"{b}|{sig}"] = stats(sort(g, sig, True)["ex"])
            res["sort_bottom"][f"{b}|{sig}"] = stats(sort(g, sig, False)["ex"])
        o5 = overlay(g, "score", 0.05)
        res["overlay"][f"{b}|score|ex5%"] = stats(o5["ex"])
        comb = g.copy()
        comb["combo"] = np.maximum(comb.groupby("month")["score"].rank(pct=True), comb.groupby("month")["出货"].rank(pct=True))
        res["overlay"][f"{b}|score或出货|ex10%"] = stats(overlay(comb, "combo", 0.1)["ex"])
    json.dump(res, open(f"{O}/strategy_v4.json", "w"), ensure_ascii=False, indent=1)
    show = pd.DataFrame(res["overlay"]).T[["ann_excess", "te", "ir", "t", "pct_months_pos", "max_dd_excess"]]
    print("== overlay (exclude top of band) ==\n", show.to_string())
    print("== top decile ==\n", pd.DataFrame(res["sort_top"]).T[["ann_excess", "te", "ir", "t", "pct_months_pos"]].to_string())
    print("== bottom decile ==\n", pd.DataFrame(res["sort_bottom"]).T[["ann_excess", "ir", "t"]].to_string())
    print(json.dumps(res["split"], ensure_ascii=False, indent=0)[:3000])
    print(json.dumps(res["by_year"], ensure_ascii=False))


if __name__ == "__main__":
    main()
