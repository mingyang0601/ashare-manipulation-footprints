"""Merge the LLM phase extractions (data/interim/llm/out/*.jsonl) into a phase-level label table.
Each row: one stock x one phase (建仓/拉抬/出货/维持股价/打压/整体) with dates and methods.
Stock names -> codes with the same resolver as the rule-based table, plus the trading-date check.
Output: data/out/manip_labels_llm.csv  (+ a comparison against data/out/manip_labels.csv)
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import build_labels as BL  # noqa: E402
import name_map as nm  # noqa: E402

LLM = f"{REPO}/data/interim/llm"
O = f"{REPO}/results"
AOK = ("60", "68", "00", "30")


def ok_date(s):
    return isinstance(s, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s) is not None


def main():
    inputs = {}
    for fp in glob.glob(f"{LLM}/in/*.jsonl"):
        for line in open(fp, encoding="utf-8"):
            d = json.loads(line)
            inputs[d["doc_id"]] = d
    outs = []
    for fp in sorted(glob.glob(f"{LLM}/out/*.jsonl")):
        for line in open(fp, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    outs.append(json.loads(line))
                except json.JSONDecodeError:
                    print("bad line in", fp)
    tab = nm.build()
    rows, unresolved, docs_seen = [], [], set()
    for o in outs:
        doc = str(o.get("doc_id"))
        if doc in docs_seen or doc not in inputs:
            continue
        docs_seen.add(doc)
        meta = inputs[doc]
        for s in o.get("stocks") or []:
            if s.get("market") not in (None, "A股"):
                continue
            name = (s.get("name") or "").strip()
            phases = [ph for ph in (s.get("phases") or []) if ok_date(ph.get("start")) and ok_date(ph.get("end"))]
            if not phases:
                continue
            a, b = min(ph["start"] for ph in phases), max(ph["end"] for ph in phases)
            code = (s.get("code") or "").strip()
            how = "code_in_text"
            if not (re.fullmatch(r"\d{6}", code) and code[:2] in AOK):
                code, how = nm.resolve(name, a, tab)
            if code is None:
                unresolved.append((doc, name))
                continue
            if BL.traded_during(code, a, b) is False:
                alt = [x for x in dict.fromkeys(BL.sina_alias_candidates(name) + sorted(tab.get(name, {})))
                       if x != code and BL.traded_during(x, a, b)]
                if not alt:
                    unresolved.append((doc, name + "(交易日期不符)"))
                    continue
                code, how = alt[0], "re-resolved_by_trading_dates"
            case_only = "仅整案区间" in (o.get("notes") or "")
            for ph in phases:
                rows.append({"doc_id": doc, "published": meta["published"], "issuer": meta["issuer"], "code": code,
                             "name_in_doc": name, "phase": ph.get("phase") or "整体", "start": ph["start"],
                             "end": ph["end"], "methods": "|".join(ph.get("methods") or []), "match": how,
                             "window_source": "case_window" if case_only else "llm_phase", "neeq": False,
                             "url": meta["url"]})
    lab = pd.DataFrame(rows).drop_duplicates(["doc_id", "code", "phase", "start", "end"])
    lab.to_csv(LABELS, index=False, encoding="utf-8-sig")
    pd.DataFrame(unresolved, columns=["doc_id", "name"]).to_csv(f"{LLM}/unresolved.csv", index=False, encoding="utf-8-sig")
    # comparison with the rule-based table
    rb = pd.read_csv(f"{O}/manip_labels.csv", dtype={"code": str, "doc_id": str})
    a_pairs = set(zip(rb["doc_id"], rb["code"].str.zfill(6)))
    b_pairs = set(zip(lab["doc_id"], lab["code"]))
    print(f"docs with output {len(docs_seen)}/{len(inputs)} | phase rows {len(lab)} | stocks {lab['code'].nunique()} "
          f"| unresolved names {len(unresolved)}")
    print(f"(doc,stock) pairs: rule-based {len(a_pairs)}, LLM {len(b_pairs)}, both {len(a_pairs & b_pairs)}, "
          f"LLM-only {len(b_pairs - a_pairs)}, rule-only {len(a_pairs - b_pairs)}")
    print("phases:", lab["phase"].value_counts().to_dict())


if __name__ == "__main__":
    main()
