"""Pass 3: Eastmoney search first A-share hit for remaining names (stock-like names only); recorded separately."""
from paths import LABELS, REPO  # noqa: E402,F401
import json, re, time, requests
FP = f"{REPO}/data/reference/former_name_map.json"
FP3 = f"{REPO}/data/reference/em_suggest_map.json"
d = json.load(open(FP, encoding="utf-8"))
out = {}
BAD = re.compile(r"[、，,\-－·]|资本|资产|有限公司|债券|转债|CWB|\d+期|\d+号|计划|基金|信托|报告|解盘|股票|利润")
for q in [k for k, v in d.items() if v is None]:
    core = re.sub(r"^(\*?ST|S\*ST|SST|G\s?)", "", q).strip()
    if len(core) < 4 or BAD.search(q) or not re.fullmatch(r"[一-鿿A-Z]+", core):
        continue
    for i in range(3):
        try:
            r = requests.get("https://searchapi.eastmoney.com/api/suggest/get",
                             params={"input": q, "type": "14", "token": "D43BF722C8E33BDC906FB84D85E326E8", "count": "5"}, timeout=20)
            data = (r.json().get("QuotationCodeTable") or {}).get("Data") or []
            break
        except Exception:
            data = []; time.sleep(3)
    a = [x for x in data if x.get("Classify") == "AStock" and x["Code"][:2] in ("60", "68", "00", "30")]
    if a:
        out[q] = a[0]["Code"]
    time.sleep(0.3)
json.dump(out, open(FP3, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("em_suggest resolved", len(out)); print(list(out.items())[:40])
