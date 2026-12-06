"""Write the manipulation decisions selected by build_labels.py into JSONL batches for the LLM pass.

Input : results/manip_cases.csv (decisions citing the manipulation articles) and the downloaded decisions.
Output: data/interim/llm/in/batch_NN.jsonl, fields doc_id, published, issuer, url, text (about 24 decisions per file).
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_labels import all_decisions  # noqa: E402
from paths import REPO  # noqa: E402

BATCH = 24


def main():
    cases = pd.read_csv(f"{REPO}/results/manip_cases.csv", dtype=str)
    docs = {d["doc_id"]: d for d in all_decisions()}
    out = f"{REPO}/data/interim/llm/in"
    os.makedirs(out, exist_ok=True)
    rows = [{"doc_id": r.doc_id, "published": r.published, "issuer": r.issuer, "url": docs[r.doc_id]["url"],
             "text": docs[r.doc_id]["content"]} for r in cases.itertuples(index=False) if r.doc_id in docs]
    for i in range(0, len(rows), BATCH):
        with open(f"{out}/batch_{i // BATCH + 1:02d}.jsonl", "w", encoding="utf-8") as f:
            for r in rows[i:i + BATCH]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "decisions in", (len(rows) + BATCH - 1) // BATCH, "batches")


if __name__ == "__main__":
    main()
