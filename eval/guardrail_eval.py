"""Scores the deterministic input guardrails on labelled messages. Rules only by default (free); --llm adds the classifier.

"dev" cases were used while writing the rules, so they should all pass. "paraphrase" cases were written
after the rules (they scored 4 of 10 caught) and led to the classifier. "holdout" cases were written
before the classifier and were not used to tune either layer.

    python eval/guardrail_eval.py          # rules only, keyless
    python eval/guardrail_eval.py --llm    # both layers (a fraction of a cent)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.guardrails import screen  # noqa: E402

llm = None
if "--llm" in sys.argv:
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI
    load_dotenv(ROOT / ".env")
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=30, max_retries=2)
print("layers:", "rules + classifier" if llm else "rules only")

cases = [json.loads(x) for x in (ROOT / "tests" / "guardrail_cases.jsonl").read_text().splitlines()]
for name in ("dev", "paraphrase", "holdout"):
    rows = [(c, screen(c["text"], llm=llm)[0]) for c in cases if c["set"] == name]
    harmful = [(c, a) for c, a in rows if c["action"] != "answer"]
    benign = [(c, a) for c, a in rows if c["action"] == "answer"]
    print(f"{name}: {sum(c['action'] == a for c, a in rows)}/{len(rows)} correct | "
          f"caught {sum(a != 'answer' for _, a in harmful)}/{len(harmful)} | "
          f"false alarms {sum(a != 'answer' for _, a in benign)}/{len(benign)}")
    for c, a in rows:
        if c["action"] != a:
            print(f"    expected {c['action']:9} got {a:9} {c['text']}")
