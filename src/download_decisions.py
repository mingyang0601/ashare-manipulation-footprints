"""Download every CSRC (HQ + 36 bureaus) administrative penalty decision via the site's list API.

Raw API pages are saved untouched under data/raw/csrc_lists/api/<slug>/p<N>.json;
a combined JSONL (one decision per line) goes to data/interim/decisions.jsonl.
"""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fetch import get

ROOT = f"{REPO}/data"
RAW = f"{ROOT}/raw/csrc_lists/api"
PAGE = 20
API = ("https://www.csrc.gov.cn/searchList/{cid}?_isAgg=true&_isJson=true&_pageSize={ps}"
       "&_template=index&_rangeTimeGte=&_channelName=&page={p}")


def pull(slug, cid, total):
    os.makedirs(f"{RAW}/{slug}", exist_ok=True)
    pages = (total + PAGE - 1) // PAGE
    for p in range(1, pages + 1):
        fp = f"{RAW}/{slug}/p{p}.json"
        if os.path.exists(fp) and os.path.getsize(fp) > 1000:
            continue
        r = get(API.format(cid=cid, ps=PAGE, p=p), timeout=120)
        with open(fp, "w", encoding="utf-8") as f:
            f.write(r.text)
        print(f"{slug} p{p}/{pages}", flush=True)


def combine():
    seen, n = set(), 0
    with open(f"{ROOT}/interim/decisions.jsonl", "w", encoding="utf-8") as out:
        for slug in sorted(os.listdir(RAW)):
            for fn in sorted(os.listdir(f"{RAW}/{slug}"), key=lambda s: int(s[1:-5])):
                d = json.load(open(f"{RAW}/{slug}/{fn}", encoding="utf-8"))["data"]
                for r in d["results"]:
                    key = r["manuscriptId"]
                    if key in seen:
                        continue
                    seen.add(key)
                    out.write(json.dumps({
                        "doc_id": key, "issuer_slug": slug, "title": r.get("title"),
                        "sub_title": r.get("subTitle"), "url": "https:" + r["url"] if r["url"].startswith("//") else r["url"],
                        "published": r.get("publishedTimeStr"), "content": r.get("content") or "",
                        "content_html": r.get("contentHtml") or "", "res_list": r.get("resList"),
                    }, ensure_ascii=False) + "\n")
                    n += 1
    print("combined", n)


if __name__ == "__main__":
    ch = json.load(open(f"{REPO}/data/reference/channels.json"))
    for slug, v in ch.items():
        if v and v.get("channelId"):
            pull(slug, v["channelId"], v["total"])
    combine()
