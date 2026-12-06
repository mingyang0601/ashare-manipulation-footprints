"""Strategy results restated with Newey-West t (3 lags) and MDE = 2.8 x SE (annualised, %/yr).
Same portfolios as strategy_v4.py / strategy_resid.py (2016-01..2026-09 formation, monthly, EW, 0.35% round trip)."""
from paths import LABELS, REPO  # noqa: E402,F401
import json

import numpy as np
import pandas as pd
import strategy_v4 as S


def nw(x, L=3):
    x = pd.Series(x).dropna().values
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for l in range(1, L + 1):
        v += 2 * (1 - l / (L + 1)) * (e[l:] @ e[:-l]) / n
    se = np.sqrt(v / n)
    return {"ann": round(float(x.mean() * 12 * 100), 2), "t_nw": round(float(x.mean() / se), 2),
            "mde_ann": round(float(2.8 * se * 12 * 100), 2), "months": int(n), "pct_pos": round(float((x > 0).mean()), 3)}


def resid_col(g, ctrl=("r20", "lu20", "ivol60", "turn20", "turn_ratio", "amihud60", "log_fmcap")):
    ctrl = list(ctrl)
    q = g.groupby("month")[ctrl + ["score"]].rank(pct=True).fillna(0.5)
    res = pd.Series(np.nan, index=g.index)
    for m, idx in g.groupby("month").groups.items():
        X = np.column_stack([np.ones(len(idx)), q.loc[idx, ctrl].values])
        yv = q.loc[idx, "score"].values
        beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
        res.loc[idx] = yv - X @ beta
    return res


p = S.load(f"{REPO}/data/interim/score_final_asof.parquet")
out = {}
for b in ("small", "mid", "all"):
    g = S.band(p, b).copy()
    o = S.overlay(g, "score", 0.1)
    out[f"{b}|剔除前10%"] = nw(o["ex"])
    out[f"{b}|剔除前10%|2016-2020"] = nw(o.loc[o["month"] <= "2020-12", "ex"])
    out[f"{b}|剔除前10%|2021-2026"] = nw(o.loc[o["month"] >= "2021-01", "ex"])
    out[f"{b}|跌停比例"] = {"kept": round(float(o["ld_keep"].mean()), 4), "excluded": round(float(o["ld_excl"].mean()), 4),
                        "band": round(float(o["ld_band"].mean()), 4)}
    for sig in ("score", "拉升", "封板", "出货", "教科书吸筹"):
        out[f"{b}|买前10%|{sig}"] = nw(S.sort(g, sig, True)["ex"])
    g["resid"] = resid_col(g)
    out[f"{b}|残差剔除前10%"] = nw(S.overlay(g, "resid", 0.1)["ex"])
json.dump(out, open(f"{REPO}/results/strategy_nw_v5.json", "w"), ensure_ascii=False, indent=1)
print(pd.DataFrame({k: v for k, v in out.items() if "跌停" not in k}).T.to_string())
print({k: v for k, v in out.items() if "跌停" in k})
