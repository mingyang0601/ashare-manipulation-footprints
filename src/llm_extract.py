"""Re-run the LLM phase extraction (optional: the released labels are in data/labels/).

Reads data/interim/llm/in/*.jsonl (from prepare_llm_inputs.py) and writes data/interim/llm/out/<same name>.jsonl,
one JSON object per decision, in the schema of prompts/llm_phase_extraction.md. Then run build_labels_llm.py.
Needs the `anthropic` package and ANTHROPIC_API_KEY. Resumable: decisions already in an output file are skipped.

Usage: python src/llm_extract.py [--model MODEL] [--dry-run]
"""
import argparse
import glob
import json
import os
import re
import time

from paths import REPO

PROMPT_FILE = f"{REPO}/prompts/llm_phase_extraction.md"


def system_prompt():
    return open(PROMPT_FILE, encoding="utf-8").read().split("\n---\n", 1)[1].strip()


def user_message(doc):
    return json.dumps({k: doc[k] for k in ("doc_id", "published", "issuer", "url", "text")}, ensure_ascii=False)


def parse(reply, doc_id):
    """Take the first JSON object in the reply; force the doc_id; fill defaults."""
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    d = json.loads(m.group(0))
    d["doc_id"] = doc_id
    d.setdefault("stocks", [])
    d.setdefault("names_stocks", bool(d["stocks"]))
    d.setdefault("case_start", None)
    d.setdefault("case_end", None)
    return d


def call(client, model, doc):
    msg = client.messages.create(model=model, max_tokens=4000, system=system_prompt(),
                                 messages=[{"role": "user", "content": user_message(doc)}])
    return "".join(getattr(b, "text", "") for b in msg.content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", "claude-sonnet-5-5"))
    ap.add_argument("--dry-run", action="store_true", help="print the size of the first request and exit")
    a = ap.parse_args()
    files = sorted(glob.glob(f"{REPO}/data/interim/llm/in/*.jsonl"))
    if not files:
        raise SystemExit("no inputs: run prepare_llm_inputs.py first")
    if a.dry_run:
        doc = json.loads(open(files[0], encoding="utf-8").readline())
        print("model:", a.model, "| system prompt chars:", len(system_prompt()), "| first user message chars:",
              len(user_message(doc)))
        return
    import anthropic
    client = anthropic.Anthropic()
    for fp in files:
        out = os.path.join(os.path.dirname(os.path.dirname(fp)), "out", os.path.basename(fp))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        done = {json.loads(x)["doc_id"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
        for line in open(fp, encoding="utf-8"):
            doc = json.loads(line)
            if doc["doc_id"] in done:
                continue
            for attempt in range(3):
                try:
                    d = parse(call(client, a.model, doc), doc["doc_id"])
                    break
                except Exception:  # retry transient API or parse errors, then stop loudly
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
            print(doc["doc_id"], "stocks:", len(d["stocks"]), flush=True)


if __name__ == "__main__":
    main()
