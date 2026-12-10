"""Citation accuracy: is the page that holds the answer among the pages the bot cites?
Needs PINECONE_API_KEY (retrieval only; no LLM calls, no cost). Run from the repo root."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.pipeline import CITE_MARGIN, RAGPipeline  # noqa: E402

HERE = Path(__file__).resolve().parent
pipe = RAGPipeline(sources=["book"])  # gold labels are book pages
qs = [json.loads(l) for f in ("questions.jsonl", "questions_holdout.jsonl") for l in (HERE / f).read_text().splitlines()]
hits, counts, missed = 0, [], []
answerable = [q for q in qs if q["answerable"]]
for q in answerable:
    ranked = pipe.retrieve(q["question"])
    parents = pipe.expand_to_parents(ranked)
    cited = {int(p["page"]) for p in parents if p["page"] not in (None, "") and p["score"] >= ranked[0][1] - CITE_MARGIN}
    hits += q["page"] in cited
    counts.append(len(cited))
    if q["page"] not in cited:
        missed.append(q["id"])
print(f"gold page cited: {hits}/{len(answerable)}   avg pages cited per answer: {sum(counts) / len(counts):.1f}   missed: {missed}")
