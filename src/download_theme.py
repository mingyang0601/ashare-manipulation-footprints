"""Second pass: bureau 行政执法 theme channels (contain penalty decisions missing from the 文种 channel). 4 bureaus at a time."""
from paths import LABELS, REPO  # noqa: E402,F401
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
import download_decisions as dd
dd.RAW = f"{REPO}/data/raw/csrc_lists/api_theme"
theme = json.load(open(f"{REPO}/data/reference/channels_theme.json"))
jobs = sorted(((s, v) for s, v in theme.items() if v and v.get("channelId")), key=lambda x: -x[1]["total"])
def run(sv):
    s, v = sv
    try:
        dd.pull(s, v["channelId"], v["total"])
    except Exception as e:
        print("FAIL", s, e, flush=True)
with ThreadPoolExecutor(4) as ex:
    list(ex.map(run, jobs))
print("theme done", flush=True)
