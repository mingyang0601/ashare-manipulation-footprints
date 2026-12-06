"""Extend daily history back to 2007 (Tencent, back-adjusted), spliced onto the existing 2014+ files.
Splice: Tencent closes are rescaled so the first overlapping day matches the existing file (sources use
different hfq bases). Also backfills quarterly shareholder counts and 龙虎榜 for 2007-2013. Resumable."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, os.path.dirname(__file__))
import akshare as ak  # noqa: E402
import pull_market as pm  # noqa: E402

D = f"{pm.D}/daily"
DONE = f"{REPO}/data/interim/backfill_done.json"
_done = set(json.load(open(DONE))) if os.path.exists(DONE) else set()


def one(code):
    if code in _done:
        return
    fp = f"{D}/{code}.parquet"
    cur = pd.read_parquet(fp)
    if cur.empty or "date" not in cur:
        _done.add(code)
        return
    cur["date"] = pd.to_datetime(cur["date"])
    if cur["date"].min() > pd.Timestamp("2014-01-10"):
        _done.add(code)  # listed after 2013: nothing to backfill
        return
    sym = ("sh" if code.startswith("6") else "sz") + code
    old = None
    for i in range(3):
        try:
            old = ak.stock_zh_a_hist_tx(symbol=sym, start_date="20070101", end_date="20140131", adjust="hfq")
            break
        except Exception:
            time.sleep(3 * (i + 1))
    if old is None or old.empty:
        _done.add(code)
        return
    old["date"] = pd.to_datetime(old["date"])
    ov = old.merge(cur[["date", "close"]], on="date", suffixes=("", "_cur"))
    if ov.empty:
        _done.add(code)
        return
    k = ov["close_cur"].iloc[0] / ov["close"].iloc[0]
    for c in ("open", "close", "high", "low"):
        old[c] = old[c] * k
    old = old[old["date"] < cur["date"].min()].copy()
    old["src"] = "tx_backfill"
    old.insert(0, "code", code) if "code" not in old else None
    keep = [c for c in cur.columns if c in old.columns]
    out = pd.concat([old[keep], cur[keep]], ignore_index=True).sort_values("date")
    out.to_parquet(fp)
    _done.add(code)
    time.sleep(random.uniform(0.2, 0.5))


def main():
    codes = sorted(f[:6] for f in os.listdir(D) if f.endswith(".parquet"))
    print("codes", len(codes), "already", len(_done), flush=True)
    with ThreadPoolExecutor(12) as ex:
        for i, _ in enumerate(ex.map(one, codes)):
            if i % 500 == 0:
                json.dump(sorted(_done), open(DONE, "w"))
                print("backfill", i, flush=True)
    json.dump(sorted(_done), open(DONE, "w"))
    # shareholder counts and 龙虎榜 for 2007-2013
    qs = [f"{y}{md}" for y in range(2007, 2014) for md in ("0331", "0630", "0930", "1231")]
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(pm.one_gdhs, qs))
    months = pd.period_range("2007-01", "2013-12", freq="M")
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(pm.one_lhb, months))
    print("backfill done", flush=True)


if __name__ == "__main__":
    main()
