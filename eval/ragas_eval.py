"""RAGAS evaluation of saved pipeline traces (eval/traces*.json from collect_traces.py).

Metrics (all computed by RAGAS with gpt-4o-mini as the judge (set EVAL_MODEL to change), on the answerable questions):
  faithfulness       are the answer's claims supported by the retrieved context?
  context_precision  is the useful context ranked/kept ahead of noise? (needs reference)
  context_recall     does the retrieved context contain what the reference answer says?
  answer_relevancy   does the answer address the question? (uses OpenAI embeddings)

Run from repo root:  python eval/ragas_eval.py traces_baseline.json
Output: eval/ragas_<traces name>.json
"""
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms.base import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

HERE = Path(__file__).resolve().parent
JUDGE_MODEL = os.getenv("EVAL_MODEL", "gpt-4o-mini")
load_dotenv(HERE.parent / ".env")


async def main(name):
    traces = [t for t in json.loads((HERE / name).read_text()) if t["answerable"]]
    client = AsyncOpenAI(timeout=60, max_retries=3)
    llm = llm_factory(JUDGE_MODEL, client=client, max_tokens=4096)
    emb = OpenAIEmbeddings(client=client, model="text-embedding-3-small")
    metrics = {
        "faithfulness": Faithfulness(llm=llm),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
    }

    async def one(t):
        # An empty context cannot support or recall anything; give RAGAS a placeholder
        # rather than crashing, which scores 0 for those metrics as it should.
        ctx = [c for c in t["contexts"] if c.strip()] or ["(no context retrieved)"]
        res = {"id": t["id"]}
        for k, m in metrics.items():
            try:
                if k == "faithfulness":
                    r = await asyncio.wait_for(m.ascore(user_input=t["question"], response=t["answer"], retrieved_contexts=ctx), 180)
                elif k == "context_precision":
                    r = await m.ascore(user_input=t["question"], reference=t["reference_answer"], retrieved_contexts=ctx)
                elif k == "context_recall":
                    r = await m.ascore(user_input=t["question"], retrieved_contexts=ctx, reference=t["reference_answer"])
                else:
                    r = await m.ascore(user_input=t["question"], response=t["answer"])
                res[k] = float(r.value)
            except Exception as e:  # keep going; record the failure instead of hiding it
                res[k] = None
                res.setdefault("errors", {})[k] = f"{type(e).__name__}: {str(e)[:120]}"
        return res

    sem = asyncio.Semaphore(4)

    async def guarded(t):
        async with sem:
            return await one(t)

    rows = await asyncio.gather(*(guarded(t) for t in traces))
    print(f"\nRAGAS on {len(rows)} answerable questions ({name})")
    for k in metrics:
        vals = [r[k] for r in rows if r.get(k) is not None]
        print(f"  {k:<18} {sum(vals) / len(vals):.2f}   (n={len(vals)})" if vals else f"  {k:<18} n/a")
    errs = [r for r in rows if r.get("errors")]
    if errs:
        print(f"  {len(errs)} rows had metric errors, e.g. {errs[0]['errors']}")
    out = HERE / f"ragas_{Path(name).stem}.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"Saved {out.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "traces_baseline.json"))
