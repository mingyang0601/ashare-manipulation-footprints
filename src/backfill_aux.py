"""2007-2013 shareholder counts and 龙虎榜; quarters/months the source does not have are skipped."""
import os, sys, warnings
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
warnings.filterwarnings("ignore"); os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, os.path.dirname(__file__))
import pull_market as pm

def safe(f, x):
    try:
        f(x)
    except Exception as e:
        print("skip", x, type(e).__name__, flush=True)

qs = [f"{y}{md}" for y in range(2007, 2014) for md in ("0331", "0630", "0930", "1231")]
with ThreadPoolExecutor(3) as ex:
    list(ex.map(lambda q: safe(pm.one_gdhs, q), qs))
months = pd.period_range("2007-01", "2013-12", freq="M")
with ThreadPoolExecutor(3) as ex:
    list(ex.map(lambda m: safe(pm.one_lhb, m), months))
print("aux done | gdhs files", len(os.listdir(f"{pm.D}/gdhs")), "| lhb files", len(os.listdir(f"{pm.D}/lhb")), flush=True)
