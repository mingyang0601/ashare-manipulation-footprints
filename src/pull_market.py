"""Pull A-share market data (resumable). Stages:
  1. gdhs   – quarterly shareholder counts, all stocks (Eastmoney datacenter), incl. announcement date
  2. lhb    – daily 龙虎榜 list by month (Eastmoney datacenter)
  3. daily  – daily OHLCV + turnover, back-adjusted (Tencent), for the union of codes seen in gdhs + SSE delist list
Universe = codes that ever appeared, so delisted stocks are kept (no survivorship bias).
"""
from paths import LABELS, REPO  # noqa: E402,F401
import os
import random
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
import akshare as ak  # noqa: E402

D = f"{REPO}/data/raw/mkt"
for sub in ("gdhs", "lhb", "daily"):
    os.makedirs(f"{D}/{sub}", exist_ok=True)


def retry(f, tries=5, base=4):
    for i in range(tries):
        try:
            return f()
        except Exception as e:
            err = e
            time.sleep(base * (i + 1) + random.random() * 2)
    raise err


def quarter_ends(start=2014, end=(2026, 9)):
    out = []
    for y in range(start, end[0] + 1):
        for md in ("0331", "0630", "0930", "1231"):
            if (y, int(md[:2])) <= end:
                out.append(f"{y}{md}")
    return out


def one_gdhs(q):
    fp = f"{D}/gdhs/{q}.parquet"
    if os.path.exists(fp):
        return
    df = retry(lambda: ak.stock_zh_a_gdhs(symbol=q))
    df.astype({"代码": str}).to_parquet(fp)
    print("gdhs", q, len(df), flush=True)
    time.sleep(1.5)


def stage_gdhs(workers=3):
    qs = quarter_ends()[::-1]  # newest first so the current universe is available early
    one_gdhs(qs[0])
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one_gdhs, qs[1:]))


def stage_latest():
    one_gdhs(quarter_ends()[-1])


def one_lhb(m):
    fp = f"{D}/lhb/{m.strftime('%Y%m')}.parquet"
    if os.path.exists(fp):
        return
    s, e = m.start_time.strftime("%Y%m%d"), m.end_time.strftime("%Y%m%d")
    try:
        df = retry(lambda: ak.stock_lhb_detail_em(start_date=s, end_date=e))
    except Exception as ex:
        print("lhb FAIL", m, ex, flush=True)
        return
    df.astype({"代码": str}).to_parquet(fp)
    print("lhb", m, len(df), flush=True)
    time.sleep(1.0)


def stage_lhb(workers=3):
    months = pd.period_range("2014-01", "2026-10", freq="M")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one_lhb, months))


def universe():
    codes = set()
    spot = f"{D}/../sina_spot.parquet"
    if os.path.exists(spot):
        codes |= set(pd.read_parquet(spot)["代码"].str[-6:])
    for fn in os.listdir(f"{D}/gdhs"):
        codes |= set(pd.read_parquet(f"{D}/gdhs/{fn}")["代码"].astype(str).str.zfill(6))
    try:
        sh = retry(lambda: ak.stock_info_sh_delist(symbol="全部"))
        codes |= set(sh["公司代码"].astype(str).str.zfill(6))
    except Exception as e:
        print("sh delist fail", e)
    # Shanghai/Shenzhen A shares only (main board, ChiNext, STAR); drop BSE/NEEQ/B shares
    keep = sorted(c for c in codes if c[:2] in ("60", "68", "00", "30"))
    return keep


_em_pause_until = [float(os.environ.get("EM_OFF", "0")) * 1e12]


def _em(code):
    """Eastmoney full history in one request; raises on rate limit."""
    wait = _em_pause_until[0] - time.time()
    if wait > 0:
        raise RuntimeError("em paused")
    try:
        df = ak.stock_zh_a_hist(symbol=code, period="daily", start_date="20140101", end_date="20261106", adjust="hfq")
    except Exception as e:
        if "RateLimit" in type(e).__name__ or "限流" in str(e):
            _em_pause_until[0] = time.time() + 400
        raise
    if df is None or len(df) == 0:
        return df
    df = df.rename(columns={"日期": "date", "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
                            "成交量": "volume", "成交额": "amount", "换手率": "turnover", "涨跌幅": "pct_chg"})
    df["volume"] = df["volume"] * 100          # 手 -> 股
    df["turnover"] = df["turnover"] / 100      # % -> fraction
    df["src"] = "em"
    return df[["date", "open", "close", "high", "low", "volume", "turnover", "amount", "pct_chg", "src"]]


def one_daily(code):
    fp = f"{D}/daily/{code}.parquet"
    if os.path.exists(fp):
        return code, "skip"
    sym = ("sh" if code.startswith("6") else "sz") + code
    try:
        df = _em(code)
        time.sleep(random.uniform(0.6, 1.2))
    except Exception:
        df = retry(lambda: ak.stock_zh_a_hist_tx(symbol=sym, start_date="20140101", end_date="20261106", adjust="hfq"),
                   tries=4, base=3)
        if df is not None and len(df):
            df["src"] = "tx"
    if df is None or len(df) == 0:
        pd.DataFrame().to_parquet(fp)
        return code, "empty"
    df.insert(0, "code", code)
    df.to_parquet(fp)
    time.sleep(random.uniform(0.3, 0.8))
    return code, len(df)


def stage_daily(workers=16):
    codes = universe()
    print("universe", len(codes), flush=True)
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(one_daily, c): c for c in codes}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:
                print("daily FAIL", futs[f], str(e)[:120], flush=True)
            if done % 200 == 0:
                print("daily", done, "/", len(codes), flush=True)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["gdhs", "lhb", "daily"]
    for s in stages:
        globals()[f"stage_{s}"]()
    print("DONE", stages)
