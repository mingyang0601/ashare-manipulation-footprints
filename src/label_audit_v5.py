"""Label audit (v5): are the LLM-extracted stocks / windows / phases supported by the decision text?
Programmatic checks on every extracted phase; a stratified random sample is printed for manual reading.
Writes aggregate rates only (data/out/label_audit_v5.json); text snippets stay in data/interim."""
import os
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_labels import all_decisions  # noqa: E402

docs = {d["doc_id"]: d for d in all_decisions()}
rows = []
for fp in sorted(glob.glob(f"{REPO}/data/interim/llm/out/*.jsonl")):
    for line in open(fp, encoding="utf-8"):
        d = json.loads(line)
        text = re.sub(r"\s+", "", docs.get(d["doc_id"], {}).get("content", ""))
        for s in d.get("stocks", []):
            if s.get("market") != "A股":
                continue
            for ph in s.get("phases", []):
                ev = re.sub(r"\s+", "", ph.get("evidence") or "")
                st, en = ph.get("start"), ph.get("end")

                def date_in(x):
                    if not x:
                        return False
                    y, m, dd = int(x[:4]), int(x[5:7]), int(x[8:10])
                    return (f"{m}月{dd}日" in text) or (f"{y}年{m}月" in text and dd in (1, 28, 29, 30, 31))
                rows.append({"doc_id": d["doc_id"], "name": s["name"], "phase": ph.get("phase"), "start": st, "end": en,
                             "methods": "|".join(ph.get("methods") or []), "evidence": ev,
                             "has_text": len(text) > 200, "name_in_text": s["name"].replace("*", "").replace("ST", "") in text,
                             "evidence_in_text": len(ev) >= 8 and ev[:20] in text,
                             "start_in_text": date_in(st), "end_in_text": date_in(en)})
t = pd.DataFrame(rows)
t = t[t["has_text"]]
agg = {"n_phase_rows": int(len(t)), "n_docs": int(t["doc_id"].nunique()),
       "name_in_text": round(float(t["name_in_text"].mean()), 3),
       "evidence_quote_found": round(float(t["evidence_in_text"].mean()), 3),
       "start_date_in_text": round(float(t["start_in_text"].mean()), 3),
       "end_date_in_text": round(float(t["end_in_text"].mean()), 3),
       "all_four": round(float(t[["name_in_text", "evidence_in_text", "start_in_text", "end_in_text"]].all(axis=1).mean()), 3),
       "by_phase": t.groupby("phase")[["name_in_text", "evidence_in_text", "start_in_text", "end_in_text"]].mean().round(3).to_dict("index")}
json.dump(agg, open(f"{REPO}/results/label_audit_v5.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(agg, ensure_ascii=False, indent=1))
# stratified sample for manual reading
smp = pd.concat([g.sample(min(len(g), n), random_state=5) for ph, g in t.groupby("phase")
                 for n in [{"拉抬": 7, "出货": 6, "建仓": 5, "整体": 6, "维持股价": 2}.get(ph, 0)] if n > 0])
smp.to_parquet(f"{REPO}/data/interim/label_audit_sample.parquet")
print(len(smp))
