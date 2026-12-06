"""Combine all decision sources, extract manipulation cases, resolve stocks -> final label tables.

Outputs (data/out):
  manip_cases.csv   one row per manipulation decision (no party names)
  manip_labels.csv  one row per (decision, stock) with the manipulation window
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import extract_labels as X  # noqa: E402
import name_map as nm  # noqa: E402

RAW = f"{REPO}/data/raw/csrc_lists"
OUT = f"{REPO}/results"
os.makedirs(OUT, exist_ok=True)

ISSUER_CN = {"csrc": "证监会", "anhui": "安徽", "beijing": "北京", "chongqing": "重庆", "dalian": "大连", "fujian": "福建",
             "gansu": "甘肃", "guangdong": "广东", "guangxi": "广西", "guizhou": "贵州", "hainan": "海南", "hebei": "河北",
             "heilongjiang": "黑龙江", "henan": "河南", "hubei": "湖北", "hunan": "湖南", "jiangsu": "江苏", "jiangxi": "江西",
             "jilin": "吉林", "liaoning": "辽宁", "neimenggu": "内蒙古", "ningbo": "宁波", "ningxia": "宁夏", "qingdao": "青岛",
             "qinghai": "青海", "shaanxi": "陕西", "shandong": "山东", "shanghai": "上海", "shanxi": "山西", "shenzhen": "深圳",
             "sichuan": "四川", "tianjin": "天津", "xiamen": "厦门", "xinjiang": "新疆", "xizang": "西藏", "yunnan": "云南",
             "zhejiang": "浙江"}


def all_decisions():
    seen = {}
    for d in ("api", "api_theme"):
        for fp in glob.glob(f"{RAW}/{d}/*/p*.json"):
            slug = fp.split("/")[-2]
            try:
                res = json.load(open(fp, encoding="utf-8"))["data"]["results"]
            except Exception:
                continue
            for r in res:
                title = r.get("title") or ""
                if d == "api_theme" and "处罚" not in title:
                    continue  # theme channels also hold supervisory letters etc.
                k = r["manuscriptId"]
                if k in seen:
                    continue
                url = r["url"]
                seen[k] = {"doc_id": k, "issuer_slug": slug, "title": title, "url": "https:" + url if url.startswith("//") else url,
                           "published": r.get("publishedTimeStr") or "", "content": r.get("content") or "",
                           "has_attachment": bool(r.get("resList")) and r.get("resList") != "[]"}
    att = f"{REPO}/data/interim/attach_text.jsonl"
    if os.path.exists(att):
        for line in open(att, encoding="utf-8"):
            a = json.loads(line)
            if a["doc_id"] in seen and len(seen[a["doc_id"]]["content"]) < 200 and len(a["content"]) > 200:
                seen[a["doc_id"]]["content"] = a["content"]
                seen[a["doc_id"]]["from_attachment"] = True
    return list(seen.values())


DAILY = f"{REPO}/data/raw/mkt/daily"
_span = {}


def trade_span(code):
    """(first, last) trading date in our daily data, or None if we have no file."""
    if code not in _span:
        fp = f"{DAILY}/{code}.parquet"
        if not os.path.exists(fp):
            _span[code] = None
        else:
            d = pd.read_parquet(fp)
            _span[code] = (str(d["date"].min())[:10], str(d["date"].max())[:10]) if len(d) and "date" in d else None
    return _span[code]


def traded_during(code, a, b):
    sp = trade_span(code)
    if sp is None or not a or not b:
        return None  # cannot check
    first, last = sp
    if b < "2014-01-01":
        # window predates our price data: only reject if the code clearly listed later (new IPO reusing the name)
        return None if first <= "2014-12-31" else False
    return first <= b and last >= a


def sina_alias_candidates(name):
    import requests
    for i in range(3):
        try:
            t = requests.get("https://suggest3.sinajs.cn/suggest/", params={"type": "11", "key": name, "name": "s"}, timeout=20).text
            break
        except Exception:
            t = ""
    m = re.search(r'="(.*)"', t)
    out = []
    for e in (m.group(1).split(";") if m else []):
        f = e.split(",")
        if len(f) >= 12 and f[1] == "11" and f[2][:2] in ("60", "68", "00", "30") and nm.norm(name) in (nm.norm(f[0]), nm.norm(f[11])):
            out.append(f[2])
    return out


def main():
    docs = all_decisions()
    print("decisions (deduped)", len(docs), "empty-text", sum(len(d["content"]) < 200 for d in docs))
    cases = pd.DataFrame([X.extract(d) for d in docs if X.is_manip(d["content"])]).sort_values("published")
    cases["law"] = cases["law"].astype(str)
    cases["issuer"] = cases["issuer"].map(ISSUER_CN).fillna(cases["issuer"])
    tab = nm.build()
    rows, mismatches = [], []
    for _, c in cases.iterrows():
        sw = json.loads(c["stock_windows"])
        nc = json.loads(c["name_codes"])
        cw = json.loads(c["code_windows"])
        resolved = {}
        for name, (a, b, how_w) in sw.items():
            if name in nc:
                code, how = nc[name], "name_code_in_text"
            else:
                code, how = nm.resolve(name, a, tab)
            if code is None:
                continue
            if how != "name_code_in_text" and traded_during(code, a, b) is False:
                # name reused by another company: look for a same-named stock that actually traded then
                alt = [x for x in dict.fromkeys(sina_alias_candidates(name) + sorted(tab.get(name, {})))
                       if x != code and traded_during(x, a, b)]
                if alt:
                    code, how = alt[0], "re-resolved_by_trading_dates"
                else:
                    mismatches.append((c["published"], name, code, a, b))
                    continue
            resolved.setdefault(code, (name, a, b, how_w, how))
        for code, (a, b, how_w) in cw.items():
            resolved.setdefault(code, ("(代码)", a, b, how_w, "code_in_text"))
        for code, (name, a, b, how_w, how) in resolved.items():
            rows.append({"doc_id": c["doc_id"], "published": c["published"], "issuer": c["issuer"], "code": code,
                         "name_in_doc": name, "start": a, "end": b, "window_source": how_w, "match": how,
                         "methods_law": c["methods_law"], "methods_text": c["methods"], "law": c["law"],
                         "neeq": c["neeq"], "insider_party": c["insider_party"], "url": c["url"]})
    labels = pd.DataFrame(rows)
    def n_unres(r):
        sw = json.loads(r["stock_windows"])
        nc = json.loads(r["name_codes"])
        return sum(n not in nc and nm.resolve(n, a, tab)[0] is None for n, (a, b, h) in sw.items())
    cases["n_names_unresolved"] = cases.apply(n_unres, axis=1)
    cases["n_stocks_resolved"] = cases["doc_id"].map(labels.groupby("doc_id")["code"].nunique()).fillna(0).astype(int)
    keep = ["doc_id", "published", "issuer", "doc_no", "title", "law", "items", "methods_law", "methods", "window_start",
            "window_end", "window_how", "n_parties", "n_accounts_max", "n_stocks_text", "n_stocks_resolved",
            "n_names_unresolved", "gain_cny", "confiscated_cny", "fine_cny", "insider_party", "neeq", "futures", "url"]
    # titles of bureau decisions often carry party names in brackets -> strip them
    cases["title"] = cases["title"].str.replace(r"[（(][^）)]*[）)]$", "", regex=True)
    cases[keep].to_csv(f"{OUT}/manip_cases.csv", index=False, encoding="utf-8-sig")
    labels.to_csv(f"{OUT}/manip_labels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mismatches, columns=["published", "name", "code_rejected", "start", "end"]).to_csv(
        f"{REPO}/data/interim/label_mismatches.csv", index=False, encoding="utf-8-sig")
    print("cases", len(cases), "labels", len(labels), "stocks", labels["code"].nunique() if len(labels) else 0,
          "| re-resolved", int((labels["match"] == "re-resolved_by_trading_dates").sum()), "| dropped", len(mismatches))


if __name__ == "__main__":
    main()
