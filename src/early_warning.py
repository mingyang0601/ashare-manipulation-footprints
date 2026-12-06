"""Early warning: how many later-penalised schemes did the as-of model flag while they were still running?

For every scheme (one stock in one penalty decision) whose labelled window overlaps 2016-01..2020-12, take the months
of the window in which the stock was scored and ask whether it was in the model's monthly top 100 at least once.
Random expectation for the same scheme: 1 - prod(1 - 100/N_m) over those months (N_m = stocks scored in month m).
Ratio observed / expected with a bootstrap over whole decisions (2,000 draws, seed 3). Lead time: months from the
first flagged month-end to the decision's publication date.

Examples: for each year 2016-2020, the flagged scheme with the earliest first flag in that year. Stocks in the
author's registered forward-test list (not distributed) are skipped when that file is present, so that no stock
on a current list is named in public material."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robustness_v5 as R  # noqa: E402

K = 100
COL = "ens_bt_t_b(已选)"
FROZEN = f"{REPO}/results/forward_2026-10_frozen.csv"


def scheme_table(s, lab, lo="2016-01", hi="2020-12", k=K, col=COL):
    """One row per (decision, stock): months scored inside the window, flagged or not, random expectation."""
    t = s[(s["month"] >= lo) & (s["month"] <= hi)].dropna(subset=[col]).copy()
    t["top"] = t.groupby("month")[col].rank(ascending=False, method="first") <= k
    n_m = t.groupby("month")["code"].size()
    top = dict(zip(zip(t["code"], t["month"]), t["top"]))
    rows = []
    for (doc, code), g in lab.groupby(["doc_id", "code"]):
        months = set()
        for r in g.itertuples(index=False):
            months.update(str(p) for p in pd.period_range(r.start[:7], r.end[:7], freq="M"))
        ms = sorted(m for m in months if (code, m) in top)
        if not ms:
            continue
        flags = [m for m in ms if top[(code, m)]]
        first = flags[0] if flags else None
        pub = g["published"].iloc[0]
        lead = ((pd.Timestamp(pub) - pd.Period(first, "M").to_timestamp(how="end")).days / 365.25) if first else np.nan
        rows.append({"doc_id": doc, "code": code, "name_in_doc": g["name_in_doc"].iloc[0],
                     "start": g["start"].min(), "end": g["end"].max(), "published": pub,
                     "months_scored": len(ms), "flagged": bool(flags), "months_flagged": len(flags),
                     "p_random": 1 - float(np.prod([1 - k / n_m[m] for m in ms])), "first_flag": first,
                     "lead_years": lead})
    return pd.DataFrame(rows)


def ratio_ci(d, nboot=2000, seed=3):
    g = d.groupby("doc_id").agg(o=("flagged", "sum"), e=("p_random", "sum"))
    O, E = g["o"].values.astype(float), g["e"].values
    idx = np.random.default_rng(seed).integers(0, len(g), (nboot, len(g)))
    bs = O[idx].sum(1) / E[idx].sum(1)
    return round(float(O.sum() / E.sum()), 2), [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])]


def summary(d):
    r, ci = ratio_ci(d)
    f = d[d["flagged"]]
    return {"schemes": int(len(d)), "decisions": int(d["doc_id"].nunique()), "flagged": int(d["flagged"].sum()),
            "flagged_share": round(float(d["flagged"].mean()), 3), "expected_random": round(float(d["p_random"].sum()), 1),
            "expected_share": round(float(d["p_random"].mean()), 3), "ratio": r, "ratio_ci95_doc": ci,
            "lead_years_median": round(float(f["lead_years"].median()), 1) if len(f) else None,
            "lead_years_iqr": [round(float(f["lead_years"].quantile(q)), 1) for q in (0.25, 0.75)] if len(f) else None}


if __name__ == "__main__":
    lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
    lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["start", "end"]).copy()
    lab["code"] = lab["code"].str.zfill(6)
    lab["days"] = (pd.to_datetime(lab["end"]) - pd.to_datetime(lab["start"])).dt.days + 1
    # scheme types, as in label_types_v5.py
    g = lab.groupby(["doc_id", "code"]).agg(span=("days", "sum"), maxspan=("days", "max"),
                                            methods=("methods", lambda x: "|".join(x.dropna())))
    ctrl_m = g["methods"].str.contains("连续交易|对倒|维持") & ~g["methods"].str.fullmatch(r"(抢帽子\|?)+")
    g["type"] = np.where((g["span"] >= 20) & ctrl_m, "control", np.where((g["maxspan"] <= 5) | ~ctrl_m, "short", "other"))
    s = R.load_scores()
    d = scheme_table(s, lab).merge(g["type"].reset_index(), on=["doc_id", "code"], how="left")
    out = {"window": "2016-01..2020-12", "k": K, "all": summary(d),
           "by_type": {ty: summary(d[d["type"] == ty]) for ty in ("control", "short")}}
    skip = set()
    if os.path.exists(FROZEN):
        skip = set(pd.read_csv(FROZEN, dtype={"code": str})["code"].str.zfill(6))
    f = d[d["flagged"] & ~d["code"].isin(skip)].copy()
    f["flag_year"] = f["first_flag"].str[:4]
    ex = f.sort_values("first_flag").groupby("flag_year").head(1)
    out["examples"] = [{"code": r.code, "name_in_doc": r.name_in_doc, "window": [r.start, r.end], "first_in_top100": r.first_flag,
                        "decision_published": r.published, "lead_years": round(float(r.lead_years), 1), "doc_id": r.doc_id}
                       for r in ex.itertuples(index=False)]
    out["examples_rule"] = ("for each year 2016-2020, the flagged scheme with the earliest first flag; stocks in the "
                            "registered forward-test list are skipped")
    json.dump(out, open(f"{R.O}/early_warning.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
