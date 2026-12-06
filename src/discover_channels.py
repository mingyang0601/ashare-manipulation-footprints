"""Find each CSRC local bureau's 行政处罚决定 channel (code + channelId)."""
from paths import LABELS, REPO  # noqa: E402,F401
import json
import re
import sys

sys.path.insert(0, ".")
from fetch import get

OUT = f"{REPO}/data/reference/channels.json"
SLUGS = ['anhui', 'beijing', 'chongqing', 'dalian', 'fujian', 'gansu', 'guangdong', 'guangxi', 'guizhou',
         'hainan', 'hebei', 'heilongjiang', 'henan', 'hubei', 'hunan', 'jiangsu', 'jiangxi', 'jilin', 'liaoning',
         'neimenggu', 'ningbo', 'ningxia', 'qingdao', 'qinghai', 'shaanxi', 'shandong', 'shanghai', 'shanxi',
         'shenzhen', 'shzyb', 'sichuan', 'szzyb', 'tianjin', 'xiamen', 'xinjiang', 'xizang', 'yunnan', 'zhejiang']


def channel(code):
    lv = get(f"https://www.csrc.gov.cn/getLocalList?channelCode={code}").json()["results"]["channelLevel"]
    last = lv[-1]
    return last["channelName"], last["channelId"], [x["channelName"] for x in lv]


def main():
    out = {"csrc": {"code": "c101928", "channelId": "28de6b87eda140cb93de4dd10d11867d", "name": "行政处罚"}}
    for slug in SLUGS:
        try:
            h = get(f"https://www.csrc.gov.cn/{slug}/").text
        except Exception as e:
            print(slug, "homepage failed", e)
            continue
        codes = sorted({int(c[1:]) for c in re.findall(r"(c1\d{5})", h)})
        block = [c for c in codes if c > 102000]
        if not block:
            print(slug, "no block codes", codes[:10])
            continue
        base = block[0]
        tried = []
        found = None
        for c in [base + 31] + [x for x in block if x != base + 31]:
            try:
                name, cid, path = channel(f"c{c}")
            except Exception:
                tried.append((c, "ERR"))
                continue
            tried.append((c, name))
            if "行政处罚" in name:
                found = {"code": f"c{c}", "channelId": cid, "name": name, "path": path}
                break
        out[slug] = found or {"error": "not found", "tried": tried[:12]}
        print(slug, found["code"] if found else "NOT FOUND", found["name"] if found else tried[:6], flush=True)
        json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
