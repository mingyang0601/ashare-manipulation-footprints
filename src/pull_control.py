"""Control / motive data (Eastmoney datacenter via AKShare), resumable:
  top10  : 十大流通股东 per report quarter (holder-level; used only to compute aggregate features)
  pledge : 股权质押比例, all stocks, last Friday of each month
  unlock : 限售解禁 detail, monthly ranges
  placement : 增发 list (one call)
Output: data/raw/ctrl/<stage>/...
"""
from paths import LABELS, REPO  # noqa: E402,F401
import datetime as dt
import os
import random
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
import akshare as ak  # noqa: E402

C = f"{REPO}/data/raw/ctrl"
for s in ("top10", "pledge", "unlock"):
    os.makedirs(f"{C}/{s}", exist_ok=True)


def retry(f, tries=4, base=5):
    for i in range(tries):
        try:
            return f()
        except Exception as e:
            err = e
            time.sleep(base * (i + 1) + random.random() * 2)
    raise err


def save(df, fp):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str)
    df.to_parquet(fp)


def top10(q):
    fp = f"{C}/top10/{q}.parquet"
    if os.path.exists(fp):
        return
    try:
        save(retry(lambda: ak.stock_gdfx_free_holding_detail_em(date=q)), fp)
        print("top10", q, flush=True)
    except Exception as e:
        print("top10 FAIL", q, type(e).__name__, flush=True)


def last_fridays(start="2014-01", end="2026-10"):
    out = []
    for p in pd.period_range(start, end, freq="M"):
        d = p.end_time.date()
        while d.weekday() != 4:
            d -= dt.timedelta(days=1)
        out.append(d.strftime("%Y%m%d"))
    return out


def pledge(d):
    fp = f"{C}/pledge/{d}.parquet"
    if os.path.exists(fp):
        return
    for back in range(0, 5):  # holiday: step back a few days
        day = (dt.datetime.strptime(d, "%Y%m%d") - dt.timedelta(days=back)).strftime("%Y%m%d")
        try:
            df = ak.stock_gpzy_pledge_ratio_em(date=day)
            if df is not None and len(df):
                save(df, fp)
                print("pledge", d, flush=True)
                return
        except Exception:
            time.sleep(2)
    print("pledge FAIL", d, flush=True)


def unlock(p):
    fp = f"{C}/unlock/{p.strftime('%Y%m')}.parquet"
    if os.path.exists(fp):
        return
    try:
        df = retry(lambda: ak.stock_restricted_release_detail_em(start_date=p.start_time.strftime("%Y%m%d"),
                                                                    end_date=p.end_time.strftime("%Y%m%d")))
        save(df, fp)
    except Exception as e:
        print("unlock FAIL", p, type(e).__name__, flush=True)


def run_top10():
    qs = [f"{y}{md}" for y in range(2014, 2027) for md in ("0331", "0630", "0930", "1231") if f"{y}{md}" <= "20260930"]
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(top10, qs[::-1]))


def run_misc():
    if not os.path.exists(f"{C}/placement.parquet"):
        save(retry(lambda: ak.stock_qbzf_em()), f"{C}/placement.parquet")
    for p in pd.period_range("2012-01", "2027-06", freq="M"):
        unlock(p)
    print("unlock done", flush=True)
    for d in last_fridays():
        pledge(d)
    print("pledge done", flush=True)


if __name__ == "__main__":
    t = threading.Thread(target=run_misc)
    t.start()
    run_top10()
    t.join()
    print("control data done", flush=True)
