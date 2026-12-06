"""Deterministic decision-cluster bootstrap CIs for every lift quoted in the report (fresh RNG, seed 3, per call)."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import cluster_doc_v5 as C  # noqa: E402
import robustness_v5 as R  # noqa: E402


def L(s, col, lo, hi, neutral=False):
    r = C.lift_doc(s, col, lo, hi, neutral=neutral, rng=np.random.default_rng(3))
    return {"lift": r["lift"], "lo": r["ci95_doc"][0], "hi": r["ci95_doc"][1], "hits": r["hits"],
            "expected": r["expected"], "n_docs": r["n_docs"]}


s = C.s.copy()
E = "ens_bt_t_b(已选)"
out = {"headline": {"2016-2020": L(s, E, "2016-01", "2020-12"), "2016-2020_size_neutral": L(s, E, "2016-01", "2020-12", True),
                    "2016-2018": L(s, E, "2016-01", "2018-12"), "2019-2020": L(s, E, "2019-01", "2020-12"),
                    "2016-2022": L(s, E, "2016-01", "2022-12")},
       "by_year": {y: L(s, E, f"{y}-01", f"{y}-12") for y in range(2016, 2023)},
       "variants": {}}
cols = ["s_" + k for k in R.SINGLE] + list(R.ENSEMBLES)
for c in cols:
    out["variants"][c] = {w: L(s, c, lo, hi) for w, (lo, hi) in
                          (("2016-2018", ("2016-01", "2018-12")), ("2019-2020", ("2019-01", "2020-12")), ("2016-2020", ("2016-01", "2020-12")))}
    out["variants"][c]["2016-2020_size_neutral"] = L(s, c, "2016-01", "2020-12", True)
# event-excluded
ev = pd.read_parquet(f"{REPO}/data/interim/event_flags_monthly.parquet")
s2 = s.merge(ev, on=["code", "month"], how="left")
s2["event_flag"] = s2["event_flag"].fillna(False)
out["event_excluded_2016_2020"] = L(s2[~s2["event_flag"]], E, "2016-01", "2020-12")
# types and decomposition (re-use the same construction as doc_ci_extra_v5)
import doc_ci_extra_v5 as X  # noqa: E402,F401  (recomputes types/resid; we only reuse its frame)
t = X.s
for ty in ("庄股型", "短线型"):
    tt = t[~((t["y"] == 1) & (t["type"] != ty))]
    out[f"type_{ty}"] = {"2016-2020": L(tt, E, "2016-01", "2020-12"), "2016-2020_size_neutral": L(tt, E, "2016-01", "2020-12", True)}
for c in ("resid", "fitted"):
    out[c] = {"2016-2020": L(t, c, "2016-01", "2020-12"), "2019-2020": L(t, c, "2019-01", "2020-12")}
json.dump(out, open(f"{REPO}/results/ci_final.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("headline", "event_excluded_2016_2020", "type_庄股型", "type_短线型", "resid", "fitted")}, ensure_ascii=False, indent=0))
print(pd.DataFrame(out["by_year"]).T.to_string())
print(pd.DataFrame({c: {w: f"{v['lift']} [{v['lo']},{v['hi']}]" for w, v in d.items()} for c, d in out["variants"].items()}).T.to_string())
