"""Out-of-sample ensemble score (as-of, 2016-01..LAST): mean within-month percentile of the chosen v4 models.
ENSEMBLE env: comma list of feature sets (default 'manual,all'). Writes data/interim/score_final_asof.parquet and
prints the same metrics as the other backtests for the ensemble.
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import backtest_v2 as V  # noqa: E402

I, O = V.I, V.O
SETS = os.environ.get("ENSEMBLE", "manual,all").split(",")


def main():
    s = None
    for k in SETS:
        t = pd.read_parquet(f"{I}/scores_v4_{k}.parquet").rename(columns={"s_asof": "s_" + k})
        keep = ["code", "month", "s_" + k] if s is not None else ["code", "month", "y", "fwd1", "fwd3", "fwd_min3",
                                                                    "q_log_fmcap", "s_" + k]
        s = t[keep] if s is None else s.merge(t[keep], on=["code", "month"])
    s = s[s["month"] >= "2016-01"].dropna(subset=["s_" + k for k in SETS]).copy()
    s["score"] = sum(s.groupby("month")["s_" + k].rank(pct=True) for k in SETS) / len(SETS)
    s.to_parquet(f"{I}/score_final_asof.parquet")
    res = {w: V.metrics(s, "score", lo, hi) for w, (lo, hi) in V.WINDOWS.items()}
    json.dump({"ensemble": SETS, "results": res}, open(f"{O}/backtest_v4_ensemble.json", "w"), ensure_ascii=False, indent=1)
    print(SETS, json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
