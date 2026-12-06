"""Build the project page, docs/index.html, from the aggregate results and figure data.

    python docs/build_page.py                      # writes docs/index.html and copies the report PDF next to it
    python docs/build_page.py --repo-url URL       # hard-code the repository link (otherwise inferred on GitHub Pages)
    python docs/build_page.py --fragment page.html # also write the page without the <html>/<head>/<body> wrapper

Inputs: results/ci_final.json, results/early_warning.json and report/figdata/*.csv (from src/make_figdata.py).
The page is one self-contained file; its charts are drawn in the browser from the numbers embedded here."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

PHASES = [  # regulator's dates for the case-study scheme (CSRC decision published 2022-03-24)
    {"key": "accumulate", "en": "Accumulate", "start": "2018-07-25", "end": "2018-10-11"},
    {"key": "pump", "en": "Pump", "start": "2018-10-12", "end": "2018-10-29"},
    {"key": "distribute", "en": "Distribute", "start": "2018-10-30", "end": "2018-11-01"},
]
PDF = "ashare-manipulation-footprints.pdf"


def page_data(root):
    fd = root / "report" / "figdata"
    ci = json.loads((root / "results" / "ci_final.json").read_text(encoding="utf-8"))
    case = pd.read_csv(fd / "case_603031.csv")
    fp = pd.read_csv(fd / "phase_footprints.csv")
    dec = pd.read_csv(fd / "decomposition.csv")
    st = pd.read_csv(fd / "strategy_small_monthly.csv")
    lag = pd.read_csv(fd / "label_lag.csv")
    lag = lag[(lag["pub_year"] >= 2015) & (lag["pub_year"] <= 2024)]

    def cum(s):
        return (((1 + s).cumprod() - 1) * 100).round(2).tolist()

    return {
        "case": {"date": case["date"].astype(str).str[:10].tolist(),
                 "price": case["close_rebased"].round(2).tolist(),
                 "turnover": (case["turnover"] * 100).round(2).tolist(),
                 "phases": PHASES},
        "footprints": fp.round(3).to_dict("records"),
        "by_year": [{"year": int(y), **{k: v[k] for k in ("lift", "lo", "hi", "hits", "expected", "n_docs")}}
                    for y, v in ci["by_year"].items()],
        "decomp": [{"part": r.part, "lift": r.lift, "lo": r.lo, "hi": r.hi, "crash": r.crash_ratio}
                   for r in dec.itertuples()],
        "strategy": {"month": st["month"].tolist(), "follow": cum(st["buy_top10"]),
                     "avoid": cum(st["exclude_top10"]), "avoid_resid": cum(st["exclude_top10_resid"])},
        "lag": lag[["pub_year", "median_lag", "q25", "q75", "n"]].round(2).to_dict("records"),
        "early": json.loads((root / "results" / "early_warning.json").read_text(encoding="utf-8")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="repository root")
    ap.add_argument("--repo-url", default="", help="repository URL for the page's code link")
    ap.add_argument("--fragment", help="also write the page body without the document wrapper")
    a = ap.parse_args()
    root = Path(a.root)
    docs = root / "docs"
    tpl = (docs / "template.html").read_text(encoding="utf-8")
    data = json.dumps(page_data(root), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    body = tpl.replace("__DATA__", data).replace("__REPO_URL__", a.repo_url)
    if a.fragment:
        Path(a.fragment).write_text(body, encoding="utf-8")
    cut = body.index("</style>") + len("</style>")
    doc = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
           "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
           + body[:cut] + "\n</head>\n<body>\n" + body[cut:].lstrip("\n") + "</body>\n</html>\n")
    (docs / "index.html").write_text(doc, encoding="utf-8")
    shutil.copy(root / "report" / PDF, docs / PDF)
    print("wrote", docs / "index.html")


if __name__ == "__main__":
    main()
