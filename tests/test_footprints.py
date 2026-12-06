"""Footprint statistics and daily flags on hand-built price paths."""
import numpy as np
import pandas as pd

import tactics_daily as TD
import validate_tactics as VT


def test_window_stats():
    T, N = 10, 3
    close = np.tile(np.array([10.0, 11.0, 12.0]), (T, 1))
    close[5:, 0] = 11.0                                     # stock 0 rises 10% at the start of the window
    m = {"close": close, "high": close * 1.01, "low": close * 0.99, "turnover": np.full((T, N), 0.02)}
    for v in VT.MEANS + VT.FLAGS:
        m[v] = np.zeros((T, N))
    s, cnt = VT.window_stats(m, 5, 9)
    assert np.isclose(s["ret_w"][0], 0.10)
    assert np.isclose(s["ret_w"][1], 0.0)
    assert np.isclose(s["turn_w"][2], 0.10)                 # 5 days x 2%
    assert (cnt == 5).all()


def test_limit_up_and_failed_limit_up(tmp_path):
    n = 120
    d = pd.DataFrame({"date": pd.bdate_range("2020-01-02", periods=n)})
    close = np.full(n, 10.0)
    close[100:] = 11.0
    d["close"], d["open"], d["high"], d["low"] = close, close, close * 1.002, close * 0.998
    d.loc[100, ["open", "high", "low", "close"]] = [10.2, 11.0, 10.1, 11.0]   # closes at +10% = limit-up
    d.loc[110, ["open", "high", "low", "close"]] = [11.0, 12.1, 10.9, 11.5]   # touches +10%, closes well below
    d.loc[110:, "close"] = 11.5
    d["volume"], d["turnover"], d["amount"] = 1e6, 0.01, 1e7
    fp = tmp_path / "600001.parquet"
    d.to_parquet(fp)
    code, x, me = TD.one(str(fp))
    assert code == "600001"
    assert x.loc[d["date"][100], "lu"] == 1
    assert x.loc[d["date"][110], "zhaban"] == 1
    assert x.loc[d["date"][110], "lu"] == 0
