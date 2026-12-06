"""Rule-based extraction of market-manipulation labels from CSRC penalty decisions.

Input : data/interim/decisions.jsonl (all penalty decisions, HQ + 36 bureaus)
Output: data/out/manip_cases.csv   – one row per manipulation decision
        data/out/manip_labels.csv  – one row per (decision, stock)
Party names / addresses are deliberately NOT extracted (only counts and roles).
"""
from paths import LABELS, REPO  # noqa: E402,F401
import calendar
import json
import re
from collections import OrderedDict
from datetime import date

import pandas as pd

ROOT = f"{REPO}/data"

ISSUER = {"csrc": "证监会"}
CN = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def cn2int(s):
    if s.isdigit():
        return int(s)
    total, num = 0, 0
    units = {"十": 10, "百": 100, "千": 1000, "万": 10000}
    for ch in s:
        if ch in CN:
            num = CN[ch]
        elif ch in units:
            total += (num or 1) * units[ch]
            num = 0
    return total + num


# ---------- which decisions are manipulation cases ----------
LAW_MANIP = re.compile(
    r"证券法》(?:（[^）]{0,10}）)?第(七十七|五十五|七十一)条|"
    r"(第二百零三条|第一百九十二条|第一百八十四条)[^。；]{0,30}所述[^。；]{0,10}操纵|"
    r"所述的?操纵(证券)?市场|构成[^。；]{0,40}操纵(证券)?市场")


def is_manip(text):
    if "操纵" not in text:
        return False
    return bool(LAW_MANIP.search(text))


# ---------- sections ----------
def fact_section(t):
    i = t.find("经查明")
    i = i if i >= 0 else 0
    ends = [t.find(k, i) for k in ("上述违法事实", "以上事实", "上述事实", "我会认为", "我局认为")]
    ends = [e for e in ends if e > i]
    return t[i: min(ends)] if ends else t[i:]


def parties_section(t):
    j = min([x for x in (t.find("依据"), t.find("经查明")) if x > 0] or [800])
    return t[:j]


def decision_section(t):
    k = max(t.rfind("决定："), t.rfind("决定:"), t.rfind("决定，"), t.rfind("决定,"))
    end = t.find("当事人应自收到", k if k > 0 else 0)
    return t[k: end if end > 0 else len(t)] if k > 0 else ""


# ---------- dates ----------
D_RANGE = re.compile(
    r"(\d{4})年(\d{1,2})月(?:(\d{1,2})日)?(?:期间)?(?:至|到|—|－|-|～|~)(?:(\d{4})年)?(?:(\d{1,2})月)?(?:(\d{1,2})日)?")
D_ONE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")


def _mk(y, m, d, end=False):
    y, m = int(y), int(m)
    if not (1990 <= y <= 2030 and 1 <= m <= 12):
        return None
    if d is None:
        d = calendar.monthrange(y, m)[1] if end else 1
    try:
        return date(y, m, int(d))
    except ValueError:
        return None


def ranges(text):
    out = []
    for m in D_RANGE.finditer(text):
        y1, m1, d1, y2, m2, d2 = m.groups()
        if m2 is None and d2 is None:
            continue
        s = _mk(y1, m1, d1)
        ey = y2 or y1
        em = m2 or m1
        e = _mk(ey, em, d2, end=True)
        if s and e and e < s and not y2:
            e = _mk(int(ey) + 1, em, d2, end=True)
        if s and e and e >= s:
            out.append((s, e, m.start(), m.end()))
    return out


def case_window(fact):
    rs = ranges(fact)
    # 1) range explicitly named the manipulation period
    for s, e, a, b in rs:
        if re.match(r"\s*[（(]?(期间)?[，,]?\s*[（(]?以下(简)?称[“\"]?(操纵|涉案|交易)期间", fact[b:b + 20]):
            return s, e, "named_period"
    if rs:
        return min(r[0] for r in rs), max(r[1] for r in rs), "span_of_ranges"
    ds = [_mk(*m.groups()) for m in D_ONE.finditer(fact)]
    ds = [d for d in ds if d]
    if ds:
        return min(ds), max(ds), "span_of_dates"
    return None, None, "none"


# ---------- stocks ----------
QUOTE = re.compile(r"[“\"]([^”\"]{2,12})[”\"]")
BAD_IN_QUOTE = ("某", "账户", "期间", "以下", "账户组", "简称", "同一", "可以", "就", "交易", "市值管理", "证券", "合同",
                "计划", "资管", "信托", "基金", "产品", "账号", "专户", "组合")


def quoted_names(fact, head=""):
    """Quoted spans that could be stock short names (account, product and party names removed)."""
    names = OrderedDict()
    for m in QUOTE.finditer(fact):
        q = m.group(1).strip()
        after = fact[m.end(): m.end() + 6]
        if any(b in q for b in BAD_IN_QUOTE) or re.search(r"\d+号|%|，|。|\d{3,}", q):
            continue
        if re.match(r"\s*(等?\d*个?)?(普通|信用)?(证券|期货)?(资金)?(账户|账号|户)", after) or (head and q in head):
            continue
        names[q] = names.get(q, 0) + 1
    return names


def stock_windows(fact, names, case_s, case_e):
    """Per-stock window from dates in sentences that mention the stock; falls back to the case window."""
    sents = re.split(r"[。；]", fact)
    out = {}
    for n in names:
        ds = []
        for s in sents:
            if f"“{n}”" in s or f'"{n}"' in s:
                for a, b, _, _ in ranges(s):
                    ds += [a, b]
                ds += [d for d in (_mk(*m.groups()) for m in D_ONE.finditer(s)) if d]
        ds = [d for d in ds if (case_s is None or d >= case_s) and (case_e is None or d <= case_e)]
        out[n] = (min(ds), max(ds), "stock_sentences") if ds else (case_s, case_e, "case_window")
    return out


NAMECODE = re.compile(r"[“\"]([^”\"]{2,12})[”\"]\s*[（(](?:证券代码|股票代码|代码)?[:：]?\s*((?:60[0-5]|688|689|00[0-3]|30[01])\d{3})[)）]")
CODE = re.compile(r"(?<![\d.,])((?:60[0-5]|688|689|00[0-3]|30[01])\d{3})(?![\d.,])")

# ---------- methods ----------
METHODS = OrderedDict([
    ("连续交易", r"集中资金优势|持股优势|连续买卖|连续交易"),
    ("对倒/自买自卖", r"实际控制的(证券)?账户之间|对倒|自买自卖|洗售"),
    ("约定交易", r"约定的时间|相互进行证券交易|串通[^。]{0,20}交易|约定交易"),
    ("虚假申报", r"虚假申报|不以成交为目的|频繁申报|撤销申报|撤单"),
    ("封涨停", r"封涨停|涨停价[^。]{0,30}(大额|大量)?申买|封单"),
    ("尾市/特定时段", r"尾市|收盘集合竞价|收市阶段|尾盘|开盘集合竞价|特定时段|特定价格"),
    ("蛊惑交易", r"蛊惑|虚假或者不确定的重大信息|编造、传播"),
    ("抢帽子", r"抢帽子|公开作出评价|公开评价|荐股|推荐股票|对证券[^。]{0,10}(评价|预测|投资建议)"),
    ("程序化", r"程序化|量化交易|交易软件|自动化交易"),
    ("跨市场/期货", r"跨市场|期货合约|期现"),
    ("信息优势/内外勾结", r"信息优势|市值管理|与[^。]{0,20}(实际控制人|控股股东|董事长)[^。]{0,10}(合谋|共谋|串通)"),
])

# statutory item -> method, per law version
ITEM_METHOD = {
    "2019": {1: "连续交易", 2: "约定交易", 3: "对倒/自买自卖", 4: "虚假申报", 5: "蛊惑交易", 6: "抢帽子", 7: "跨市场/期货", 8: "其他"},
    "2005": {1: "连续交易", 2: "约定交易", 3: "对倒/自买自卖", 4: "其他"},
    "1998": {1: "连续交易", 2: "约定交易", 3: "对倒/自买自卖", 4: "其他"},
}
ITEM = re.compile(r"(第七十七条|第五十五条|第七十一条)第一款((?:第?[（(]?[一二三四五六七八][)）]?项?[、，,和及与]?)+)")


def amount(s, wan):
    v = float(s.replace(",", "").replace("，", ""))
    return v * 10000 if wan else v


def money(pattern, text):
    vals = []
    for m in re.finditer(pattern, text):
        try:
            vals.append(amount(m.group("v"), m.group("w")))
        except Exception:
            pass
    return vals


def extract(rec):
    t = rec["content"].replace("\r", "").replace("　", " ")
    fact = fact_section(t)
    head = parties_section(t)
    dec = decision_section(t)
    s, e, how = case_window(fact)

    law = "2005" if re.search(r"2005年(修订的)?《(中华人民共和国)?证券法》", t) else (
        "2019" if "第五十五条" in t else ("1998" if "第七十一条" in t else ("2005" if "第七十七条" in t else "")))
    items = sorted({CN[x] for m in ITEM.finditer(t) for x in re.findall(r"[一二三四五六七八]", m.group(2))})
    methods = [k for k, p in METHODS.items() if re.search(p, fact)]
    methods_law = [ITEM_METHOD.get(law, {}).get(i) for i in items]
    methods_law = [m for m in methods_law if m]

    acc = [cn2int(x) for x in re.findall(r"([\d]+|[一二三四五六七八九十百]+)个(?:证券|信用|他人)?(?:证券)?账户", fact)]
    n_stocks_text = [cn2int(x) for x in re.findall(r"([\d]+|[一二三四五六七八九十百]+)只(?:股票|证券)", t)]

    gains = re.findall(r"(违法所得|获利|盈利|亏损)[^。；]{0,25}?(合计|共计|总计|累计)?(?P<v>-?[\d,]+(?:\.\d+)?)(?P<w>万)?元", fact)
    gain = None
    if gains:
        tot = [g for g in gains if g[1]]
        g = tot[0] if tot else gains[0]
        gain = amount(g[2], g[3]) * (-1 if g[0] == "亏损" else 1)

    confisc = money(r"没收[^。；]{0,30}?违法所得(?P<v>[\d,]+(?:\.\d+)?)(?P<w>万)?元", dec)
    fines = money(r"处以(?P<v>[\d,]+(?:\.\d+)?)(?P<w>万)?元(?:的)?罚款", dec)
    m_no = re.search(r"〔(\d{4})〕(\d+)号", (rec["title"] or "") + t[:400])

    n_parties = len(re.findall(r"[，,]\s*(男|女)[，,。）)\s]", head)) + len(
        re.findall(r"(有限公司|有限责任公司|合伙企业|基金管理)[^。]{0,4}[。，,]", head[:400]))
    insider = bool(re.search(r"董事长|总经理|实际控制人|控股股东|董事|监事|高级管理人员|时任", head))

    names = quoted_names(fact, head)
    codes = list(OrderedDict.fromkeys(CODE.findall(fact)))
    sw = stock_windows(fact, names, s, e)
    name_codes = {n: c for n, c in NAMECODE.findall(fact)}
    sents = re.split(r"[。；]", fact)
    code_w = {}
    for c in codes:
        ds = []
        for sent in sents:
            if c in sent:
                for a, b, _, _ in ranges(sent):
                    ds += [a, b]
                ds += [d for d in (_mk(*m.groups()) for m in D_ONE.finditer(sent)) if d]
        ds = [d for d in ds if (s is None or d >= s) and (e is None or d <= e)]
        code_w[c] = [str(min(ds)), str(max(ds)), "code_sentences"] if ds else [str(s) if s else None, str(e) if e else None, "case_window"]
    return {
        "doc_id": rec["doc_id"], "issuer": rec["issuer_slug"], "title": rec["title"],
        "doc_no": f"〔{m_no.group(1)}〕{m_no.group(2)}号" if m_no else "",
        "published": rec["published"][:10], "url": rec["url"], "law": law,
        "items": ",".join(map(str, items)), "methods_law": "|".join(methods_law), "methods": "|".join(methods),
        "window_start": s, "window_end": e, "window_how": how,
        "n_accounts_max": max(acc) if acc else None, "n_stocks_text": max(n_stocks_text) if n_stocks_text else None,
        "gain_cny": gain, "confiscated_cny": sum(confisc) if confisc else None, "fine_cny": sum(fines) if fines else None,
        "n_parties": n_parties or None, "insider_party": insider,
        "neeq": bool(re.search(r"全国中小企业股份转让系统|新三板|挂牌公司|做市商|做市业务", t)),
        "futures": bool(re.search(r"期货合约|期货交易管理条例", t)),
        "quoted_names": "|".join(names), "codes_in_text": "|".join(codes), "text_len": len(t),
        "name_codes": json.dumps(name_codes, ensure_ascii=False),
        "code_windows": json.dumps(code_w, ensure_ascii=False),
        "stock_windows": json.dumps({k: [str(a) if a else None, str(b) if b else None, h] for k, (a, b, h) in sw.items()},
                                    ensure_ascii=False),
    }


def load(path=f"{ROOT}/interim/decisions.jsonl"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


if __name__ == "__main__":
    rows = [extract(r) for r in load() if is_manip(r["content"])]
    df = pd.DataFrame(rows).sort_values("published")
    df.to_csv(f"{ROOT}/interim/manip_cases_raw.csv", index=False, encoding="utf-8-sig")
    print(len(df), "manipulation decisions")
    print(df["issuer"].value_counts().head(10).to_dict())
    print(df[["window_how"]].value_counts().to_dict())
