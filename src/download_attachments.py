"""Decisions published only as attachments (doc/docx/wps/pdf): download, convert to text.
Raw files -> data/raw/attach/<doc_id>/ ; text -> data/interim/attach_text.jsonl
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(__file__))
from fetch import get  # noqa: E402

RAW = f"{REPO}/data/raw/csrc_lists"
ATT = f"{REPO}/data/raw/attach"
OUT = f"{REPO}/data/interim/attach_text.jsonl"
BASE = "https://www.csrc.gov.cn"


def empties():
    out = {}
    for d in ("api", "api_theme"):
        for fp in glob.glob(f"{RAW}/{d}/*/p*.json"):
            slug = fp.split("/")[-2]
            for r in json.load(open(fp, encoding="utf-8"))["data"]["results"]:
                if d == "api_theme" and "处罚" not in (r.get("title") or ""):
                    continue
                if len(r.get("content") or "") < 200:
                    out[r["manuscriptId"]] = (slug, r)
    return out


def links(r):
    rl = r.get("resList")
    if isinstance(rl, str):
        try:
            rl = json.loads(rl.replace("'", '"').replace("True", "true").replace("False", "false"))
        except Exception:
            rl = []
    urls = [(BASE + x["filePath"], x.get("fileName", "")) for x in (rl or []) if x.get("filePath")]
    page_dir = ("https:" + r["url"]).rsplit("/", 1)[0] if r["url"].startswith("//") else r["url"].rsplit("/", 1)[0]
    for m in re.finditer(r'href="(common/preview_resource\.action\?id=[0-9a-f]+&(?:amp;)?type=(\w+)[^"]*)"', r.get("contentHtml") or ""):
        href = m.group(1).replace("&amp;", "&")
        urls.append((f"{page_dir}/{href}", f"x.{m.group(2)}"))
        urls.append((f"{BASE}/{href}", f"x.{m.group(2)}"))
    return urls


_tl = threading.local()
_ids = iter(range(100))
_lock = threading.Lock()


def to_text(fp):
    ext = fp.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return subprocess.run(["pdftotext", "-layout", fp, "-"], capture_output=True, text=True, timeout=120).stdout
    if not hasattr(_tl, "prof"):
        with _lock:
            _tl.prof = f"/tmp/claude-0/-home-claude/8eea0bca-f41f-56f0-bf52-b43bf9fc1416/scratchpad/lo_profile_{next(_ids)}"
    outdir = os.path.dirname(fp)
    subprocess.run(["soffice", f"-env:UserInstallation=file://{_tl.prof}", "--headless", "--convert-to",
                    "txt:Text (encoded):UTF8", "--outdir", outdir, fp], capture_output=True, timeout=180)
    txt = os.path.splitext(fp)[0] + ".txt"
    return open(txt, encoding="utf-8", errors="ignore").read() if os.path.exists(txt) else ""


def main():
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["doc_id"] for l in open(OUT, encoding="utf-8")}
    em = empties()
    print("attachment-only decisions", len(em), "already", len(done), flush=True)
    out = open(OUT, "a", encoding="utf-8")

    def work(item):
        doc_id, (slug, r) = item
        if doc_id in done:
            return
        if True:
            d = f"{ATT}/{doc_id}"
            os.makedirs(d, exist_ok=True)
            text, src = "", ""
            for i, (u, name) in enumerate(links(r)):
                ext = (name.rsplit(".", 1)[-1] or "bin").lower()
                if ext not in ("doc", "docx", "wps", "pdf"):
                    continue
                fp = f"{d}/f{i}.{ext}"
                try:
                    resp = get(u, timeout=90, tries=3)
                    if len(resp.content) < 500 or resp.content[:15].lower().startswith(b"<!doctype html") or resp.content[:6] == b"<html>":
                        continue
                    open(fp, "wb").write(resp.content)
                    t = to_text(fp)
                except Exception as e:
                    print("fail", doc_id, str(e)[:80], flush=True)
                    continue
                if len(t) > len(text):
                    text, src = t, u
            line = json.dumps({"doc_id": doc_id, "issuer_slug": slug, "title": r.get("title"), "url": "https:" + r["url"]
                               if r["url"].startswith("//") else r["url"], "published": r.get("publishedTimeStr") or "",
                               "content": text, "attach_url": src}, ensure_ascii=False) + "\n"
            with _lock:
                out.write(line)
                out.flush()

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, list(em.items())))
    out.close()
    print("attachments done", flush=True)


if __name__ == "__main__":
    main()
