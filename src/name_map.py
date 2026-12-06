"""Resolve stock short names quoted in decisions to 6-digit codes.

Sources (name as it appeared at the time wherever possible):
  龙虎榜 monthly lists (historical names), gdhs quarterly files, SSE/SZSE delisting lists.
"""
from paths import LABELS, REPO  # noqa: E402,F401
import glob
import json
import os
import re
import unicodedata
from collections import defaultdict

import pandas as pd

D = f"{REPO}/data/raw/mkt"
FW = str.maketrans("ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ０１２３４５６７８９", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def norm(name):
    n = unicodedata.normalize("NFKC", str(name)).translate(FW).replace(" ", "").upper()
    n = re.sub(r"^(\*?S?\*?ST|S\*ST|SST|S)(?=[一-鿿])", "", n)
    n = re.sub(r"^退市|退$|^XD|^XR|^DR|^N(?=[一-鿿])|^C(?=[一-鿿])", "", n)
    return n


def build():
    """name -> {code: [first_seen, last_seen]}"""
    seen = defaultdict(dict)

    def add(name, code, d):
        code = str(code).zfill(6)
        if not re.fullmatch(r"\d{6}", code):
            return
        for k in {str(name).strip(), norm(name)}:
            if not k:
                continue
            a = seen[k].get(code)
            seen[k][code] = [min(a[0], d), max(a[1], d)] if a else [d, d]

    for fp in sorted(glob.glob(f"{D}/lhb/*.parquet")):
        df = pd.read_parquet(fp)
        if len(df):
            for code, name, day in df[["代码", "名称", "上榜日"]].itertuples(index=False):
                add(name, code, str(day)[:10])
    for fp in sorted(glob.glob(f"{D}/gdhs/*.parquet")):
        q = os.path.basename(fp)[:8]
        q = f"{q[:4]}-{q[4:6]}-{q[6:]}"
        df = pd.read_parquet(fp)
        for code, name in df[["代码", "名称"]].itertuples(index=False):
            add(name, code, q)
    for fp in glob.glob(f"{D}/../delist_*.parquet"):
        df = pd.read_parquet(fp)
        for code, name in df[["公司代码", "公司简称"]].itertuples(index=False):
            add(name, code, "1990-01-01")
    spot = f"{D}/../sina_spot.parquet"
    if os.path.exists(spot):
        for code, name in pd.read_parquet(spot)[["代码", "名称"]].itertuples(index=False):
            add(name, str(code)[-6:], "2026-11-06")
    # Sina former-name histories (undated) kept separately: used only when no dated match exists
    undated = defaultdict(set)
    for fp in glob.glob(f"{D}/../names/*.json"):
        code = os.path.basename(fp)[:6]
        for name in json.load(open(fp, encoding="utf-8")) or []:
            for k in {str(name).strip(), norm(name)}:
                if k:
                    undated[k].add(code)
    fm = f"{REPO}/data/reference/former_name_map.json"
    if os.path.exists(fm):  # former names verified against each stock's own name history
        for name, code in json.load(open(fm, encoding="utf-8")).items():
            if code:
                for k in {str(name).strip(), norm(name)}:
                    undated[k].add(code)
    seen["__undated__"] = undated
    em = f"{REPO}/data/reference/em_suggest_map.json"
    seen["__em__"] = {}
    if os.path.exists(em):  # Eastmoney search hits, not cross-verified: kept as their own match type
        for name, code in json.load(open(em, encoding="utf-8")).items():
            seen["__em__"][str(name).strip()] = code
    return seen


def resolve(name, when, table):
    """Pick the code whose name-validity span is closest to `when` (YYYY-MM-DD)."""
    for k in (name.strip(), norm(name)):
        cands = table.get(k)
        if not cands:
            continue
        if len(cands) == 1:
            return next(iter(cands)), "unique"
        if when:
            def dist(span):
                a, b = span
                return 0 if a <= when <= b else min(abs(pd.Timestamp(when) - pd.Timestamp(a)).days,
                                                    abs(pd.Timestamp(when) - pd.Timestamp(b)).days)
            best = sorted(cands.items(), key=lambda kv: dist(kv[1]))
            return best[0][0], f"closest_of_{len(cands)}"
        return sorted(cands)[0], f"ambiguous_{len(cands)}"
    und = table.get("__undated__", {})
    for k in (name.strip(), norm(name)):
        c = und.get(k)
        if c:
            return (next(iter(c)), "former_name") if len(c) == 1 else (sorted(c)[0], f"former_ambiguous_{len(c)}")
    em = table.get("__em__", {})
    if name.strip() in em:
        return em[name.strip()], "em_suggest"
    return None, "unresolved"
