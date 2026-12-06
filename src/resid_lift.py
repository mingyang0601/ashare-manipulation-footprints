"""Lift (later-penalised precision) of the part of the score NOT explained by known anomalies."""
from paths import LABELS, REPO  # noqa: E402,F401
import numpy as np
import pandas as pd
import backtest_v2 as V

s = pd.read_parquet(f"{REPO}/data/interim/score_final_asof.parquet")
p = pd.read_parquet(f"{REPO}/data/interim/panel_llm_tact.parquet",
                    columns=["code", "month", "r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"])
s = s.merge(p, on=["code", "month"], how="left")
s = s[(s["month"] >= "2016-01") & (s["month"] <= "2022-12")].copy()
ctrl = ["r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"]
q = s.groupby("month")[ctrl + ["score"]].rank(pct=True).fillna(0.5)
res = pd.Series(np.nan, index=s.index)
for m, idx in s.groupby("month").groups.items():
    X = np.column_stack([np.ones(len(idx)), q.loc[idx, ctrl].values])
    yv = q.loc[idx, "score"].values
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res.loc[idx] = yv - X @ beta
s["resid"] = res
s["ctrl_only"] = q["score"] - res  # fitted part
for col in ("score", "resid", "ctrl_only"):
    for w, (lo, hi) in V.WINDOWS.items():
        r = V.metrics(s, col, lo, hi)
        print(col, w[:6], "lift", r["lift"], r["lift_ci95"], "sn", r["size_neutral_lift"], "crash", r["crash_ratio"])
