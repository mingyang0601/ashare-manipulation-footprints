"""Pass 2: Sina suggest returns the alias it matched (field 11); accept only exact matches on name or alias."""
from paths import LABELS, REPO  # noqa: E402,F401
import json, os, sys, time, re
import requests
sys.path.insert(0, os.path.dirname(__file__))
import name_map as nm
FP = f"{REPO}/data/reference/former_name_map.json"
d = json.load(open(FP, encoding="utf-8"))
todo = [k for k, v in d.items() if v is None]
hit = 0
for q in todo:
    txt = ""
    for i in range(4):
        try:
            txt = requests.get("https://suggest3.sinajs.cn/suggest/", params={"type": "11", "key": q, "name": "s"}, timeout=20).text
            break
        except Exception:
            time.sleep(3 * (i + 1))
    m = re.search(r'="(.*)"', txt)
    best = None
    for e in (m.group(1).split(";") if m else []):
        f = e.split(",")
        if len(f) < 12 or f[1] != "11" or f[2][:2] not in ("60", "68", "00", "30"):
            continue
        if nm.norm(q) in (nm.norm(f[0]), nm.norm(f[11])):
            best = f[2]
            break
    if best:
        d[q] = best; hit += 1
    time.sleep(0.4)
json.dump(d, open(FP, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("pass2 resolved", hit, "of", len(todo), "| total resolved", sum(v is not None for v in d.values()), "of", len(d))
