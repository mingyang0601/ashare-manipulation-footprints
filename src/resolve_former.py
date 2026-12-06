"""Resolve former stock names: Eastmoney search proposes candidate codes, Sina name history confirms them.
Only accepted when the queried name (or its normalized form) appears in the candidate's own name history.
Output: data/interim/former_name_map.json  {name: code}
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import requests

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
sys.path.insert(0, os.path.dirname(__file__))
import akshare as ak  # noqa: E402
import name_map as nm  # noqa: E402

I = f"{REPO}/data/interim"
NAMES = f"{REPO}/data/raw/names"
OUT = f"{I}/former_name_map.json"
os.makedirs(NAMES, exist_ok=True)
EM = "https://searchapi.eastmoney.com/api/suggest/get"
TOKEN = "D43BF722C8E33BDC906FB84D85E326E8"


def history(code):
    fp = f"{NAMES}/{code}.json"
    if os.path.exists(fp):
        v = json.load(open(fp, encoding="utf-8"))
        if v is not None:
            return v
    for i in range(3):
        try:
            v = ak.stock_info_change_name(symbol=code)["name"].astype(str).tolist()
            json.dump(v, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
            return v
        except Exception:
            time.sleep(2 * (i + 1))
    return []


def candidates(name):
    for i in range(3):
        try:
            r = requests.get(EM, params={"input": name, "type": "14", "token": TOKEN, "count": "5"}, timeout=20)
            data = (r.json().get("QuotationCodeTable") or {}).get("Data") or []
            return [d["Code"] for d in data if d.get("Classify") == "AStock" and d["Code"][:2] in ("60", "68", "00", "30")]
        except Exception:
            time.sleep(2 * (i + 1))
    return []


def resolve(name):
    for code in candidates(name):
        hist = history(code)
        if name in hist or nm.norm(name) in {nm.norm(h) for h in hist}:
            return name, code
    return name, None


def main():
    tab = nm.build()
    names = set()
    import extract_labels as X
    import build_labels as B
    for d in B.all_decisions():
        if not X.is_manip(d["content"]):
            continue
        r = X.extract(d)
        nc = json.loads(r["name_codes"])
        for n, (a, b, h) in json.loads(r["stock_windows"]).items():
            if n not in nc and nm.resolve(n, a, tab)[0] is None:
                names.add(n)
    done = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    todo = sorted(n for n in names if n not in done)
    print("unresolved distinct names", len(names), "to query", len(todo), flush=True)
    with ThreadPoolExecutor(3) as ex:
        for n, code in ex.map(resolve, todo):
            done[n] = code
    json.dump(done, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print("resolved", sum(v is not None for v in done.values()), "of", len(done))


if __name__ == "__main__":
    main()
