"""Aggregate series for the report and showcase page (no current-stock scores are written)."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import strategy_nw_v5 as SN  # noqa: E402  (loads strategy panel)
import strategy_v4 as S  # noqa: E402

FD = f"{REPO}/report/figdata"
O = f"{REPO}/results"

# 1. lift by year (decision-cluster CI, the deterministic intervals in ci_final.json)
ci = json.load(open(f"{O}/ci_final.json"))
rows = [{"year": int(y), **{k: r[k] for k in ("lift", "hits", "expected", "n_docs", "lo", "hi")}} for y, r in ci["by_year"].items()]
pd.DataFrame(rows).to_csv(f"{FD}/lift_by_year.csv", index=False)

# 2. phase footprints
val = json.load(open(f"{O}/tactics_validation.json"))
keys = ["ret_w", "relturn", "amp", "lshadow", "shake", "heavydown", "ushadow", "absorb_w", "lu", "flatvol"]
names = {"ret_w": "Window return", "relturn": "Turnover vs own norm", "amp": "Intraday range",
         "lshadow": "Lower shadow", "shake": "Intraday plunge & recovery", "heavydown": "High-volume down days",
         "ushadow": "Upper shadow", "absorb_w": "Sideways volume (turnover / range)", "lu": "Limit-up days",
         "flatvol": "Volume spike, flat price"}
ph = {"建仓": "Accumulate", "拉抬": "Pump", "出货": "Distribute", "维持股价": "Support"}
fp = []
for k in keys:
    for c, e in ph.items():
        s = val["by_phase"][c]["stats"][k]
        fp.append({"metric": names[k], "phase": e, "pct": s["mean_pct"], "lo": s["ci95"][0], "hi": s["ci95"][1],
                   "n": val["by_phase"][c]["n_rows"]})
pd.DataFrame(fp).to_csv(f"{FD}/phase_footprints.csv", index=False)

# 3. decomposition: full score / known-factor part / manipulation-specific part
ext = json.load(open(f"{O}/doc_ci_extra_v5.json"))
ens = json.load(open(f"{O}/backtest_v4_ensemble.json"))
pick = lambda r: {k: r["2016-2020"][k] for k in ("lift", "lo", "hi")}  # noqa: E731
dec = [{"part": "Full score", **pick(ci["headline"]), "crash_ratio": ens["results"]["mature_2016_2020"]["crash_ratio"]},
       {"part": "Known-factor part", **pick(ci["fitted"]), "crash_ratio": ext["fitted"]["crash_ratio_2016_2020"]},
       {"part": "Manipulation-specific part", **pick(ci["resid"]), "crash_ratio": ext["resid"]["crash_ratio_2016_2020"]}]
pd.DataFrame(dec).to_csv(f"{FD}/decomposition.csv", index=False)

# 4. strategy monthly series (small-cap band)
p = SN.p
g = S.band(p, "small").copy()
ov = S.overlay(g, "score", 0.1)[["month", "ex"]].rename(columns={"ex": "exclude_top10"})
fl = S.sort(g, "score", True)[["month", "ex"]].rename(columns={"ex": "buy_top10"})
g["resid"] = SN.resid_col(g)
rs = S.overlay(g, "resid", 0.1)[["month", "ex"]].rename(columns={"ex": "exclude_top10_resid"})
st = ov.merge(fl, on="month").merge(rs, on="month")
st.to_csv(f"{FD}/strategy_small_monthly.csv", index=False)

# 5. label lag by publication year
lab = pd.read_csv(LABELS, dtype={"code": str, "doc_id": str})
lab = lab[~lab["neeq"].astype(bool)].dropna(subset=["end", "published"])
case = lab.groupby("doc_id").agg(end=("end", "max"), pub=("published", "first"))
case["lag"] = (pd.to_datetime(case["pub"]) - pd.to_datetime(case["end"])).dt.days / 365.25
case["pub_year"] = pd.to_datetime(case["pub"]).dt.year
lag = case.groupby("pub_year").agg(median_lag=("lag", "median"), q25=("lag", lambda x: x.quantile(.25)),
                                   q75=("lag", lambda x: x.quantile(.75)), n=("lag", "size")).reset_index()
lag.to_csv(f"{FD}/label_lag.csv", index=False)

# 6. case study (public CSRC decision): 603031, 2018 phases
d = pd.read_parquet(f"{REPO}/data/raw/mkt/daily/603031.parquet")
d["date"] = pd.to_datetime(d["date"])
d = d[(d["date"] >= "2018-06-15") & (d["date"] <= "2018-12-14")].sort_values("date")
for c in ("close", "volume", "turnover"):
    d[c] = pd.to_numeric(d[c], errors="coerce")
d["close_rebased"] = d["close"] / d["close"].iloc[0] * 100
d[["date", "close_rebased", "turnover"]].to_csv(f"{FD}/case_603031.csv", index=False)
print(pd.read_csv(f"{FD}/lift_by_year.csv").to_string())
print(pd.read_csv(f"{FD}/decomposition.csv").to_string())
print(lag.to_string())
print(st.describe().round(4))
print(d.head(3), len(d))
