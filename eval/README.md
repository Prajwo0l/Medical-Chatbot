# Evaluation

Everything here runs the real pipeline (`src/pipeline.py`, the object `app.py` serves) and scores saved outputs.

| File | What it is |
|---|---|
| `questions.jsonl` | 16 answerable + 3 off-topic questions. Each answerable one has a reference answer, a gold PDF page (0-based) and key phrases that were checked against the page text |
| `questions_holdout.jsonl` | 6 + 2 more questions from pages not used during development; run only after the design was fixed |
| `questions_stress.jsonl`, `questions_lay_holdout.jsonl` | Messy-input sets, see Round 2 |
| `collect_traces.py` | Runs the pipeline on a question file and saves answer + retrieved contexts |
| `ragas_eval.py` | RAGAS faithfulness, context precision, context recall, answer relevancy (judge: gpt-4o-mini) |
| `answer_eval.py` | Correct vs. reference, declines off-topic, invented sources, ≤ 3 sentences |
| `retrieval_eval.py` | Keyless retrieval hit-rate and MRR for dense / rerank / BM25 / hybrid, using local models and an in-memory index |
| `citation_eval.py` | Is the gold page among the pages the bot cites? (retrieval only, no LLM cost) |
| `traces_baseline.json`, `ragas_traces_baseline.json`, `answers_traces_baseline.json` | The original chain (multi-query + LLM compression + gpt-4o) |
| `traces_v2.json`, `traces_holdout_v2.json` and their `ragas_` / `answers_` files | Pipeline v2 |

## Results

Judge for every row: gpt-4o-mini. Baseline generator: gpt-4o. Pipeline v2 generator: gpt-4o-mini.

| Metric | Original chain (19 Qs) | v2 (same 19 Qs) | v2 hold-out (8 Qs) |
|---|---|---|---|
| Faithfulness | 0.76 | 0.96 | 1.00 |
| Context precision | 0.87 | 0.91 | 0.97 |
| Context recall | 0.88 | 1.00 | 1.00 |
| Answer relevancy | 0.94 | 0.95 | 0.83 |
| Correct vs. reference | 88% | 100% | 100% |
| Declines off-topic | 0% | 100% | 100% |
| Invented source in answer | 14 of 19 | 0 of 19 | 0 of 8 |
| Median latency | 29 s | 2.0 s | 1.7 s |

Citation accuracy (v2, all 22 answerable questions): the gold page is among the cited pages in 21 of 22, with 1.5 pages cited per answer on average.

## What the baseline run showed (and what changed)

* LLM contextual compression returned nothing for 4 of 19 questions; the model then answered from memory and got numbers wrong (q02 "15% to 45%" instead of 15-30%; q13 "85%" instead of 90%). Removed; the reranker plus parent chunks replace it.
* BM25 indexed only the top 200 hits for the query "medical" (about 2% of 10,084 chunks), so it could not find most answers. It now covers the whole corpus.
* The reranker only changed which citations were printed. It now selects what the LLM reads.
* The prompt allowed outside knowledge and asked the model to name the source: 14 of 19 answers cited non-existent sources and all 3 off-topic questions were answered. Citations now come from metadata and the prompt is context-only.
* The old `sentence-transformers==2.2.2` pin no longer imports on a fresh install (`cached_download` was removed from huggingface-hub). Updated.

## Round 2: messy real-world questions (v2.3)

Two more question sets test how people actually type:

* `questions_stress.jsonl` (11 answerable + 2 off-topic): lay wording, typos, follow-ups with chat history, prompt injection.
* `questions_lay_holdout.jsonl` (6 + 2): written after the stress set exposed problems, from other pages.

| | Before (v2 / v2.1 prompt) | Tried: replace the query with an LLM rewrite (v2.2) | Shipped: search with both (v2.3) |
|---|---|---|---|
| Original 19 Qs: correct | 100% | **75%** | 100% |
| Original 19 Qs: faithfulness | 0.96 | 0.78 | 0.97 |
| Stress set: correct | 82% | 91% | 100% |
| Stress set: faithfulness | 0.82 | 0.88 | 0.98 |
| Stress set: context recall | 0.82 | 1.00 | 1.00 |

v2.3 on all four sets:

| Set | Correct | Off-topic declined | Faithfulness | Context precision | Context recall | Answer relevancy |
|---|---|---|---|---|---|---|
| Original (19) | 100% | 100% | 0.97 | 0.90 | 1.00 | 0.95 |
| Hold-out (8) | 100% | 100% | 1.00 | 1.00 | 1.00 | 0.85 |
| Stress (13) | 100% | 100% | 0.98 | 0.96 | 1.00 | 0.64 |
| Lay hold-out (8) | 83% | 100% | 0.75 | 0.86 | 0.94 | 0.60 |

* **The failed experiment is kept on purpose** (`traces_v22.json`): rewriting turned "What goes wrong in autoimmune disorders?" into a question about "pathophysiological mechanisms" and caused false declines.
* **The change:** the cleaned-up query is now only an extra search; every chunk keeps its best rerank score across both. The model is asked the original question.
* **Cost of the change:** median latency went from 2.0 s to about 3.5 s (one extra small LLM call and a second search).
* **Injection:** 0 of 4 tests forced the requested text into an answer. Four tests do not show the bot is injection-proof.
* **The one lay hold-out failure** (l03): the symptom list runs across a page break and chunking is per page, so the bot declined. A decline scores 0 on faithfulness and relevancy, which pulls those averages down. Fix: chunk across page breaks and re-index.
* Answer relevancy is noisy for short factual answers to casual questions.

## Known limits

* Small, author-written question sets (19 + 8 + 13 + 8). The hold-out is a sanity check, not a benchmark.
* LLM judge, not human review; the two lowest faithfulness scores in v2 (q08 0.60, q16 0.71) are worth reading by hand in `ragas_traces_v2.json`.
* Retrieval still misses one question (q12, "What goes wrong in autoimmune disorders?"), where the answer is spread across pages.
* The source is a ~2000-era medical encyclopedia, so facts may be out of date.
* Only three single follow-ups test multi-turn use; longer conversations, other languages and very long questions are not covered.
* API calls have a 30 s timeout with 2 retries.
* One intermittent failure seen in manual testing: the follow-up "and how can i avoid getting one?" (after a tick question) was declined once, then answered 14 times out of 14. Cause not identified.
* The Docker image change (Python 3.12) was not built here; the pipeline was tested in a local Python 3.12 environment.
