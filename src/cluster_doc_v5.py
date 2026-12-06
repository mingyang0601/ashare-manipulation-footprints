"""Doc-level clusters: each positive stock-month is assigned to the earliest-published decision covering it.
Re-computes the headline lifts with doc-level cluster bootstrap (union-find clusters are the conservative bound)."""
import os
from paths import LABELS, REPO  # noqa: E402,F401
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robustness_v5 as R  # noqa: E402

lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["start", "end"]).copy()
lab["code"] = lab["code"].str.zfill(6)
rows = []
for r in lab.itertuples(index=False):
    for p in pd.period_range(r.start[:7], r.end[:7], freq="M"):
        rows.append((r.code, str(p), r.published, r.doc_id))
cm = pd.DataFrame(rows, columns=["code", "month", "pub", "doc"]).sort_values("pub").drop_duplicates(["code", "month"])
docmap = dict(zip(zip(cm["code"], cm["month"]), cm["doc"]))


def lift_doc(s, col, lo, hi, k=100, neutral=False, nboot=2000, rng=np.random.default_rng(3)):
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
    pos["cl"] = [docmap.get((c, m), c + m) for c, m in zip(pos["code"], pos["month"])]
    g = pos.groupby("cl")[["h", "e"]].sum()
    H, E = g["h"].values, g["e"].values
    idx = rng.integers(0, len(g), (nboot, len(g)))
    bs = H[idx].sum(1) / E[idx].sum(1)
    return {"lift": round(float(H.sum() / E.sum()), 2), "ci95_doc": [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])],
            "n_docs": int(len(g)), "hits": int(H.sum()), "expected": round(float(E.sum()), 1)}


s = R.load_scores()
out = {}
for c in ["ens_bt_t_b(已选)", "s_base", "s_base_tact", "s_tact"]:
    out[c] = {w: lift_doc(s, c, lo, hi) for w, (lo, hi) in R.WINDOWS.items()}
    out[c]["2016-2020_size_neutral"] = lift_doc(s, c, "2016-01", "2020-12", neutral=True)
json.dump(out, open(f"{R.O}/cluster_doc_v5.json", "w"), ensure_ascii=False, indent=1)
for c, d in out.items():
    print(c, {w: (v["lift"], v["ci95_doc"], v["n_docs"]) for w, v in d.items()})
