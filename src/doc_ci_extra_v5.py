"""Doc-level cluster CIs for (a) label types and (b) the residual (known-factor-removed) score."""
import os
from paths import LABELS, REPO  # noqa: E402,F401
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster_doc_v5 as C  # noqa: E402  (builds docmap and scores on import)
import robustness_v5 as R  # noqa: E402

s = C.s.copy()
# types
lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["start", "end"]).copy()
lab["code"] = lab["code"].str.zfill(6)
lab["days"] = (pd.to_datetime(lab["end"]) - pd.to_datetime(lab["start"])).dt.days + 1
g = lab.groupby(["doc_id", "code"]).agg(span=("days", "sum"), maxspan=("days", "max"),
                                        methods=("methods", lambda x: "|".join(x.dropna())))
ctrl_m = g["methods"].str.contains("连续交易|对倒|维持") & ~g["methods"].str.fullmatch(r"(抢帽子\|?)+")
g["type"] = np.where((g["span"] >= 20) & ctrl_m, "庄股型", np.where((g["maxspan"] <= 5) | ~ctrl_m, "短线型", "中间"))
lab = lab.merge(g["type"].reset_index(), on=["doc_id", "code"])
rows = [(r.code, str(p), r.type) for r in lab.itertuples(index=False) for p in pd.period_range(r.start[:7], r.end[:7], freq="M")]
lm = pd.DataFrame(rows, columns=["code", "month", "type"])
ty = lm.groupby(["code", "month"])["type"].agg(lambda x: "庄股型" if "庄股型" in set(x) else ("中间" if "中间" in set(x) else "短线型")).reset_index()
s = s.merge(ty, on=["code", "month"], how="left")
out = {}
for t_ in ("庄股型", "短线型"):
    t = s[~((s["y"] == 1) & (s["type"] != t_))]
    out[t_] = {"2016-2020": C.lift_doc(t, "ens_bt_t_b(已选)", "2016-01", "2020-12"),
               "2016-2020_size_neutral": C.lift_doc(t, "ens_bt_t_b(已选)", "2016-01", "2020-12", neutral=True)}
# residual of the ensemble on known factors
p = pd.read_parquet(f"{REPO}/data/interim/panel_llm_tact.parquet",
                    columns=["code", "month", "r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"])
s = s.merge(p, on=["code", "month"], how="left")
ctrl = ["r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"]
q = s.groupby("month")[ctrl + ["ens_bt_t_b(已选)"]].rank(pct=True).fillna(0.5)
res = pd.Series(np.nan, index=s.index)
for m, idx in s.groupby("month").groups.items():
    X = np.column_stack([np.ones(len(idx)), q.loc[idx, ctrl].values])
    yv = q.loc[idx, "ens_bt_t_b(已选)"].values
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res.loc[idx] = yv - X @ beta
s["resid"] = res
s["fitted"] = q["ens_bt_t_b(已选)"] - res
for c in ("resid", "fitted"):
    out[c] = {"2016-2020": C.lift_doc(s, c, "2016-01", "2020-12"), "2019-2020": C.lift_doc(s, c, "2019-01", "2020-12"),
              "crash_ratio_2016_2020": R.lift_cluster(s, c, "2016-01", "2020-12", R.clusters())["crash_ratio"]}
json.dump(out, open(f"{R.O}/doc_ci_extra_v5.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
