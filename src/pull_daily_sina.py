"""Second daily-price worker group (Sina), walking the current listing from the end; skips files already written."""
from paths import LABELS, REPO  # noqa: E402,F401
import os, random, time, warnings
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
warnings.filterwarnings("ignore"); os.environ.setdefault("TQDM_DISABLE", "1")
import akshare as ak
D = f"{REPO}/data/raw/mkt/daily"
spot = pd.read_parquet(f"{REPO}/data/raw/sina_spot.parquet")
codes = sorted({c for c in spot["代码"] if c[2:4] in ("60", "68", "00", "30")}, reverse=True)
def one(sym):
    code = sym[-6:]; fp = f"{D}/{code}.parquet"
    if os.path.exists(fp): return
    for i in range(3):
        try:
            df = ak.stock_zh_a_daily(symbol=sym, start_date="20140101", end_date="20261106", adjust="hfq")
            break
        except Exception:
            time.sleep(5 * (i + 1)); df = None
    if df is None or len(df) == 0 or os.path.exists(fp): return
    df = df[["date", "open", "close", "high", "low", "volume", "turnover", "amount"]].copy()
    df.insert(0, "code", code); df["src"] = "sina"
    df.to_parquet(fp); time.sleep(random.uniform(0.4, 0.9))
with ThreadPoolExecutor(2) as ex:
    for i, _ in enumerate(ex.map(one, codes)):
        if i % 300 == 0: print("sina", i, flush=True)
print("sina done", flush=True)
