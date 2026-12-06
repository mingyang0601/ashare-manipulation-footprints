"""Resolve extra names (e.g. from the LLM pass): Sina search exact alias first, then Eastmoney search."""
from paths import LABELS, REPO  # noqa: E402,F401
import json, re, sys, time, os
import pandas as pd, requests
sys.path.insert(0, os.path.dirname(__file__))
import name_map as nm
FM = f"{REPO}/data/reference/former_name_map.json"
EMF = f"{REPO}/data/reference/em_suggest_map.json"
fm = json.load(open(FM, encoding="utf-8")); em = json.load(open(EMF, encoding="utf-8"))
names = sorted({re.sub(r"\(交易日期不符\)$", "", n) for n in pd.read_csv(sys.argv[1])["name"].astype(str)})
got_s = got_e = 0
for q in names:
    if fm.get(q) or em.get(q):
        continue
    txt = ""
    for i in range(3):
        try:
            txt = requests.get("https://suggest3.sinajs.cn/suggest/", params={"type": "11", "key": q, "name": "s"}, timeout=20).text; break
        except Exception:
            time.sleep(3)
    m = re.search(r'="(.*)"', txt); hit = None
    for e in (m.group(1).split(";") if m else []):
        f = e.split(",")
        if len(f) >= 12 and f[1] == "11" and f[2][:2] in ("60", "68", "00", "30") and nm.norm(q) in (nm.norm(f[0]), nm.norm(f[11])):
            hit = f[2]; break
    if hit:
        fm[q] = hit; got_s += 1; continue
    core = re.sub(r"^(\*?ST|S\*ST|SST|G\s?)", "", q).strip()
    if len(core) >= 3 and re.fullmatch(r"[一-鿿A-Z]+", core):
        try:
            r = requests.get("https://searchapi.eastmoney.com/api/suggest/get", params={"input": q, "type": "14", "token": "D43BF722C8E33BDC906FB84D85E326E8", "count": "5"}, timeout=20)
            a = [x for x in ((r.json().get("QuotationCodeTable") or {}).get("Data") or []) if x.get("Classify") == "AStock" and x["Code"][:2] in ("60", "68", "00", "30")]
            if a and (len(core) >= 4 or len(set(core) & set(a[0]["Name"])) >= 2):
                em[q] = a[0]["Code"]; got_e += 1
        except Exception:
            pass
    time.sleep(0.4)
json.dump(fm, open(FM, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
json.dump(em, open(EMF, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("names", len(names), "sina-verified", got_s, "em", got_e)
