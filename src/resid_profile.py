from paths import LABELS, REPO  # noqa: E402,F401
import numpy as np
import pandas as pd
s = pd.read_parquet(f"{REPO}/data/interim/score_final_asof.parquet")
cols = ["r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap", "r2_60", "ac1_60", "smooth60",
        "relturn20", "amp20", "lshadow20", "heavydown20", "gapfade20", "n_lhb_3m", "hold_chg", "r60", "close_high20", "flatvol20"]
p = pd.read_parquet(f"{REPO}/data/interim/panel_llm_tact.parquet", columns=["code", "month"] + cols)
s = s.merge(p, on=["code", "month"], how="left")
s = s[(s["month"] >= "2016-01")].copy()
ctrl = ["r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"]
q = s.groupby("month")[cols + ["score"]].rank(pct=True)
qf = q.fillna(0.5)
res = pd.Series(np.nan, index=s.index)
for m, idx in s.groupby("month").groups.items():
    X = np.column_stack([np.ones(len(idx)), qf.loc[idx, ctrl].values])
    yv = qf.loc[idx, "score"].values
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    res.loc[idx] = yv - X @ beta
s["resid"] = res
s["r_raw"] = s.groupby("month")["score"].rank(ascending=False)
s["r_res"] = s.groupby("month")["resid"].rank(ascending=False)
out = pd.DataFrame({"raw_top100": q[s["r_raw"] <= 100][cols].mean(), "resid_top100": q[s["r_res"] <= 100][cols].mean()}).round(2)
print(out.to_string())
print("overlap of top100 (avg per month):", round(s[(s.r_raw <= 100) & (s.r_res <= 100)].groupby("month").size().mean(), 1))
