"""Detection metrics on synthetic panels: an informative score must show lift, a random one must not."""
import numpy as np
import pandas as pd

import backtest_v2 as V
import robustness_v5 as R


def panel(seed=0, months=24, n=600, informative=True):
    rng = np.random.default_rng(seed)
    out = []
    for m in pd.period_range("2016-01", periods=months, freq="M"):
        y = (rng.random(n) < 0.02).astype(int)
        s = y * 1.5 + rng.normal(size=n) if informative else rng.normal(size=n)
        out.append(pd.DataFrame({"code": [f"{i:06d}" for i in range(n)], "month": str(m), "y": y, "s": s,
                                 "q_log_fmcap": rng.random(n), "fwd_min3": rng.normal(-0.02, 0.1, n)}))
    return pd.concat(out, ignore_index=True)


def test_lift_informative_vs_random():
    hi = V.metrics(panel(), "s", "2016-01", "2017-12", k=50)
    lo = V.metrics(panel(seed=2, informative=False), "s", "2016-01", "2017-12", k=50)
    assert hi["lift"] > 3
    assert 0.5 < lo["lift"] < 1.6


def test_cluster_lift_matches_hand_count():
    p = panel(seed=1)
    r = R.lift_cluster(p, "s", "2016-01", "2017-12", {c: c for c in p["code"].unique()}, k=50, nboot=200)
    t = p.copy()
    t["top"] = t.groupby("month")["s"].rank(ascending=False, method="first") <= 50
    hits = int((t["top"] & (t["y"] == 1)).sum())
    expected = sum(g["y"].sum() * 50 / len(g) for _, g in t.groupby("month"))
    assert abs(r["lift"] - hits / expected) < 0.006
    assert r["ci95_cluster"][0] <= r["lift"] <= r["ci95_cluster"][1]
