"""Former short names (曾用名) for every A-share code ever seen, via Sina. Resumable; output data/raw/names/<code>.json."""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import os
import random
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
import akshare as ak  # noqa: E402

R = f"{REPO}/data/raw"
OUT = f"{R}/names"
os.makedirs(OUT, exist_ok=True)


def all_codes():
    codes = set()
    spot = pd.read_parquet(f"{R}/sina_spot.parquet")
    codes |= set(spot["代码"].str[-6:])
    for fp in glob.glob(f"{R}/mkt/gdhs/*.parquet"):
        codes |= set(pd.read_parquet(fp)["代码"].astype(str).str.zfill(6))
    for fp in glob.glob(f"{R}/mkt/lhb/*.parquet"):
        df = pd.read_parquet(fp)
        if len(df):
            codes |= set(df["代码"].astype(str).str.zfill(6))
    for fp in glob.glob(f"{R}/delist_*.parquet"):
        codes |= set(pd.read_parquet(fp)["公司代码"].astype(str).str.zfill(6))
    return sorted(c for c in codes if c[:2] in ("60", "68", "00", "30"))


def one(code):
    fp = f"{OUT}/{code}.json"
    if os.path.exists(fp):
        return
    for i in range(4):
        try:
            df = ak.stock_info_change_name(symbol=code)
            names = [] if df is None or len(df) == 0 else df["name"].astype(str).tolist()
            json.dump(names, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
            time.sleep(random.uniform(0.4, 0.9))
            return
        except Exception:
            time.sleep(3 * (i + 1))
    json.dump(None, open(fp, "w"))


if __name__ == "__main__":
    codes = all_codes()
    pd.Series(codes).to_csv(f"{R}/universe_codes.csv", index=False, header=["code"])
    print("codes", len(codes), flush=True)
    with ThreadPoolExecutor(2) as ex:
        for i, _ in enumerate(ex.map(one, codes)):
            if i % 500 == 0:
                print("names", i, flush=True)
    print("names done", flush=True)
