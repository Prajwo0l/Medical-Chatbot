"""Run the REAL chatbot pipeline (src/pipeline.py, the same object app.py serves) on every eval
question and save the traces. (traces_baseline.json was produced by the original chain in
the previous app.py and is kept as the "before" measurement.)

Every evaluator (ragas_eval.py, answer_eval.py) reads a saved eval/traces_*.json file, so the expensive
pipeline runs once and all metrics are computed on identical outputs.

Needs OPENAI_API_KEY + PINECONE_API_KEY in .env and the populated "medical-chatbot" index.
Run from the repo root:  python eval/collect_traces.py [--limit N] [--questions FILE] [--out FILE]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import RAGPipeline  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="answerable questions to run (+1 out-of-scope)")
    ap.add_argument("--out", default="traces.json")
    ap.add_argument("--questions", default="questions.jsonl")
    ap.add_argument("--sources", default=None, help="e.g. book or book,medlineplus")
    args = ap.parse_args()

    qs = [json.loads(l) for l in (HERE / args.questions).read_text().splitlines()]
    if args.limit:
        qs = [q for q in qs if q["answerable"]][: args.limit] + [q for q in qs if not q["answerable"]][:1]

    pipe = RAGPipeline(sources=args.sources.split(",") if args.sources else None)
    traces = []
    for q in qs:
        t0 = time.time()
        res = pipe.answer(q["question"], q.get("history", []))
        traces.append({
            **q,
            "answer": res["answer"],
            "contexts": res["contexts"],
            "context_pages": res["context_pages"],
            "context_titles": res["context_titles"],
            "citations": res["citations"],
            "top_rerank_score": round(res["top_score"], 2),
            "abstained": res["abstained"],
            "seconds": round(time.time() - t0, 1),
            "condensed_query": res["query"],
            "cleaned_query": res["cleaned_query"],
        })
        print(f"{q['id']} {traces[-1]['seconds']}s  score={res['top_score']:.1f}  answer={res['answer'][:90]!r}", flush=True)
        (HERE / args.out).write_text(json.dumps(traces, indent=1, ensure_ascii=False))
    print(f"Saved {len(traces)} traces to eval/{args.out}")


if __name__ == "__main__":
    main()
