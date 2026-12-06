"""Lift by label type: '庄股型' (multi-day control: >=20 calendar days of labelled windows for the stock in the case,
methods include 连续交易/对倒/维持股价) vs '短线型' (all windows <=5 days, or only 抢帽子/虚假申报/尾市 methods).
Other-type positives are dropped from the evaluation (neither hits nor negatives)."""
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
lab["days"] = (pd.to_datetime(lab["end"]) - pd.to_datetime(lab["start"])).dt.days + 1
g = lab.groupby(["doc_id", "code"]).agg(span=("days", "sum"), maxspan=("days", "max"),
                                        methods=("methods", lambda x: "|".join(x.dropna())))
ctrl_m = g["methods"].str.contains("连续交易|对倒|维持") & ~g["methods"].str.fullmatch(r"(抢帽子\|?)+")
g["type"] = np.where((g["span"] >= 20) & ctrl_m, "庄股型",
                     np.where((g["maxspan"] <= 5) | ~ctrl_m, "短线型", "中间"))
lab = lab.merge(g["type"].reset_index(), on=["doc_id", "code"])
rows = []
for r in lab.itertuples(index=False):
    for p in pd.period_range(r.start[:7], r.end[:7], freq="M"):
        rows.append((r.code, str(p), r.type))
lm = pd.DataFrame(rows, columns=["code", "month", "type"]).drop_duplicates()
types = lm.groupby(["code", "month"])["type"].agg(lambda x: "庄股型" if "庄股型" in set(x) else ("中间" if "中间" in set(x) else "短线型")).reset_index()
s = R.load_scores()
s = s.merge(types, on=["code", "month"], how="left")
cl = R.clusters()
out = {"cases_by_type": g["type"].value_counts().to_dict(), "pos_months_2016_2020": {}, "lift": {}}
win = s[(s["month"] >= "2016-01") & (s["month"] <= "2020-12")]
out["pos_months_2016_2020"] = win.loc[win["y"] == 1, "type"].value_counts().to_dict()
for ty in ("庄股型", "短线型"):
    t = s[~((s["y"] == 1) & (s["type"] != ty))].copy()
    out["lift"][ty] = {w: R.lift_cluster(t, "ens_bt_t_b(已选)", lo, hi, cl) for w, (lo, hi) in
                       (("2016-2020", ("2016-01", "2020-12")), ("2016-2022", ("2016-01", "2022-12")))}
    out["lift"][ty]["2016-2020_size_neutral"] = R.lift_cluster(t, "ens_bt_t_b(已选)", "2016-01", "2020-12", cl, neutral=True)
json.dump(out, open(f"{R.O}/label_types_v5.json", "w"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(out, ensure_ascii=False, indent=1))
