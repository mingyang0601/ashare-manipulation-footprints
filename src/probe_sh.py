"""Find Shenzhen A-share codes that traded since 2014 but are missing from the universe (mostly delisted),
by probing Tencent's kline endpoint once per unseen code; then download their full daily history."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(__file__))
import pull_market as pm  # noqa: E402

URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
OUT = f"{REPO}/data/raw/sh_probe_found.csv"


def probe(code):
    sym = "sh" + code
    for i in range(3):
        try:
            r = requests.get(URL, params={"_var": "k", "param": f"{sym},day,2014-01-01,2026-11-06,640,", "r": "0.5"}, timeout=20)
            t = r.text
            j = json.loads(t[t.find("={") + 1:]) if "={" in t else {}
            d = (j.get("data") or {}).get(sym) or {}
            rows = d.get("day") or d.get("qfqday") or []
            return code, len(rows)
        except Exception:
            time.sleep(2 * (i + 1))
    return code, -1


def main():
    known = set(pm.universe()) | {f[:6] for f in os.listdir(f"{pm.D}/daily")}
    cands = [f"{n:06d}" for rng in (range(600000, 606000), range(688000, 690000)) for n in rng]
    cands = [c for c in cands if c not in known]
    print("probing", len(cands), flush=True)
    found = []
    with ThreadPoolExecutor(16) as ex:
        for code, n in ex.map(probe, cands):
            if n > 0:
                found.append(code)
    pd.Series(sorted(found)).to_csv(OUT, index=False, header=["code"])
    print("found", len(found), flush=True)
    os.environ["EM_OFF"] = "1"
    pm._em_pause_until[0] = 1e18
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(pm.one_daily, found))
    print("probe+daily done", flush=True)


if __name__ == "__main__":
    main()
