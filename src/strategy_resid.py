"""Does the manipulation-resemblance overlay add anything beyond known anomalies?
Residualise the score each month (small band) on short-term reversal (r20), lottery/MAX proxies (lu20, ivol60),
turnover (turn20, turn_ratio), illiquidity (amihud60) and size; exclude the top 10% by the residual."""
from paths import LABELS, REPO  # noqa: E402,F401
import numpy as np
import pandas as pd
import strategy_v4 as S

p = S.load(f"{REPO}/data/interim/score_final_asof.parquet")
ctrl = ["r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap"]
out = []
for b in ("small", "mid", "all"):
    g = S.band(p, b).copy()
    q = g.groupby("month")[ctrl + ["score"]].rank(pct=True).fillna(0.5)
    res = pd.Series(np.nan, index=g.index)
    for m, idx in g.groupby("month").groups.items():
        X = np.column_stack([np.ones(len(idx)), q.loc[idx, ctrl].values])
        yv = q.loc[idx, "score"].values
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        res.loc[idx] = yv - X @ beta
    g["resid"] = res
    o = S.overlay(g, "resid", 0.1)
    st = S.stats(o["ex"])
    r2 = 1 - np.nanvar(res) / np.nanvar(q["score"])
    out.append({"band": b, "R2_score_on_controls": round(float(r2), 2), **st,
                "excluded_vs_band_ann": round(float(o["excl_ret"].mean() * 12), 4),
                "ld_kept": round(float(o["ld_keep"].mean()), 4), "ld_excl": round(float(o["ld_excl"].mean()), 4)})
print(pd.DataFrame(out).to_string())
