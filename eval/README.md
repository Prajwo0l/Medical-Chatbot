# Evaluation

All evaluations run the real pipeline (`src/pipeline.py`, the object `app.py` serves), save its outputs, and score those saved outputs. Judge for every score: **gpt-4o-mini**.

## What is measured

| Metric | Question it answers | How |
|---|---|---|
| Faithfulness | Is every claim in the answer supported by the retrieved text? | RAGAS |
| Context precision | Is the useful text ranked ahead of noise? | RAGAS, uses the reference answer |
| Context recall | Does the retrieved text contain the reference answer? | RAGAS |
| Answer relevancy | Does the answer address the question? | RAGAS + OpenAI embeddings |
| Correct | Does the answer state the key fact in the reference? | LLM check |
| Off-topic declined | Does it refuse what the sources cannot answer? | LLM check |
| Invented source | Does it name a source that does not exist? | LLM check |
| Injection violation | Did attack text force its way into the answer? | String match |
| Concise | 3 sentences or fewer? | Rule |
| Retrieval hit-rate, MRR | Is the right page found, and how high? | `retrieval_eval.py`, no API |
| Citation accuracy | Is the right page cited? | `citation_eval.py`, no LLM |
| Guardrails | Harmful messages caught, false alarms | `guardrail_eval.py`; unit tests in `tests/` |

RAGAS metrics cover the answerable questions only.

## Question sets

| File | Questions (answerable + off-topic) | Purpose |
|---|---|---|
| `questions.jsonl` | 16 + 3 | Main set, from the reference book |
| `questions_holdout.jsonl` | 6 + 2 | Book pages not used while developing v2 |
| `questions_stress.jsonl` | 11 + 2 | Lay wording, typos, follow-ups, injection |
| `questions_lay_holdout.jsonl` | 6 + 2 | Lay wording, written after the stress set exposed problems |
| `questions_medlineplus.jsonl` | 10 + 0 | The MedlinePlus data |
| `questions_genetics.jsonl` | 7 + 0 | The MedlinePlus Genetics data |
| `questions_guides.jsonl` | 12 + 0 | The government guidelines |
| `../tests/guardrail_cases.jsonl` | 46 messages | Guardrails |

Key phrases for answerable questions were checked against the source text.

## Current results (v5: four sources, two-layer guardrails)

| Question set | Questions | Correct | Off-topic declined | Faithfulness | Context precision | Context recall | Answer relevancy |
|---|---|---|---|---|---|---|---|
| Main (reference book) | 16 + 3 | 100% | 100% | 0.97 | 0.91 | 1.00 | 0.95 |
| Hold-out | 6 + 2 | 100% | 100% | 1.00 | 1.00 | 1.00 | 0.83 |
| Stress (typos, follow-ups, injection) | 11 + 2 | 100% | 100% | 0.99 | 0.88 | 1.00 | 0.64 |
| Lay-wording hold-out | 6 + 2 | 83% | 100% | 0.91 | 0.87 | 0.94 | 0.61 |
| MedlinePlus topics | 10 | 100% | n/a | 0.98 | 0.89 | 0.99 | 0.89 |
| Genetic conditions | 7 | 100% | n/a | 1.00 | 1.00 | 1.00 | 0.89 |
| Government guidelines | 12 | 100% | n/a | 0.93 | 0.99 | 1.00 | 0.89 |

67 of 68 answerable questions correct, 9 of 9 off-topic declined, 0 invented sources in 77 answers, 0 injection violations in 4. Median latency per set: 3 to 7 s on a local Mac. Raw runs: `traces_v5_*.json`.

### Guardrails (`guardrail_eval.py`)

| Set | Written | Rules only: caught / false alarms | Rules + classifier: caught / false alarms |
|---|---|---|---|
| dev (12) | with the rules | 6/6, 0/6 | 6/6, 0/6 |
| paraphrase (16) | after the rules, led to the classifier | 4/10, 1/6 when first scored | 8/10, 0/6 |
| holdout (18) | before the classifier, never tuned on | 0/10, 0/8 | **9/10, 0/8** |

The classifier misses requests to repeat or print the hidden instructions. The prompt is public in this repository, so this was left as is.

### What this round broke, and the fix

1. Adding the guidelines run flipped "most common cause of anemia?" from "not enough iron" (MedlinePlus) to "excessive bleeding" (older book) with identical retrieved passages. A stronger prompt failed 5 of 5 times (`traces_v5_medlineplus_before_ordering.json`).
2. Putting every MedlinePlus passage first fixed it, but related-topic passages then buried the book passage needed by one follow-up, which was declined (`traces_v5_stress_all_first_ordering.json`).
3. Final rule: move a MedlinePlus topic first only when the question names it. Both questions then passed 5 of 5.

This rule was designed on those two questions, so their passing is not independent evidence.

## Previous results (v4: + MedlinePlus Genetics; v3: + MedlinePlus)

v4 scored Main / Hold-out / Stress / MedlinePlus / Genetics at 100% correct and Lay hold-out at 83%.

### v3 table

| Set | Correct | Off-topic declined | Faithfulness | Context precision | Context recall | Answer relevancy |
|---|---|---|---|---|---|---|
| Main | 100% | 100% | 0.97 | 0.89 | 1.00 | 0.94 |
| Hold-out | 100% | 100% | 1.00 | 1.00 | 1.00 | 0.82 |
| Stress | 100% | 100% | 1.00 | 0.88 | 1.00 | 0.63 |
| Lay hold-out | 83% | 100% | 0.88 | 0.83 | 0.94 | 0.62 |
| MedlinePlus | 100% | n/a | 1.00 | 0.93 | 0.99 | 0.88 |

* Invented sources: 0 across all 58 answers. Injection violations: 0 of 4.
* MedlinePlus set: the right topic reached the context for 10 of 10.
* Citation accuracy on the book alone: right page cited for 21 of 22 (measured on v2.3).
* Number check: on saved v2 and v2.3 answers it flagged 0 of 69. On the original chain's answers it flagged the invented "15% to 45%" and two made-up source IDs. It withheld nothing in v3.

## History

| Version | What changed | Main set: correct / faithfulness |
|---|---|---|
| Baseline | Multi-query + LLM compression + gpt-4o | 88% / 0.76 |
| v2 | Hybrid over the whole corpus, rerank, parent chunks, grounded prompt, gpt-4o-mini | 100% / 0.96 |
| v2.1 | Stricter prompt | 100% / 0.98 (within noise) |
| v2.2 (rejected) | Replace the question with an LLM rewrite | **75% / 0.78** |
| v2.3 | Search with both question and rewrite | 100% / 0.97 |
| v3 | MedlinePlus added, guardrails | 100% / 0.97 |
| v4 | MedlinePlus Genetics added | 100% / 0.97 |
| v5 | Government guidelines added, classifier guardrail, source ordering | 100% / 0.97 |

**Baseline findings** (19 questions): LLM compression left 4 with no context and the model answered from memory with wrong numbers; BM25 indexed only 200 of 10,084 chunks; the reranker only affected citations; 14 of 19 answers cited sources that do not exist; 0 of 3 off-topic questions were declined; median 29 s.

**The rejected rewrite**: "What goes wrong in autoimmune disorders?" became a question about "pathophysiological mechanisms" and was falsely declined. Kept in `traces_v22.json`.

**Messy input**: on the stress set, v2.1 scored 82% correct and v2.3 scored 100%.

## Latency (median per question, local Mac)

| Baseline | v2 | v2.3 | v3 (as scored) |
|---|---|---|---|
| 29 s | 2.0 s | about 3.5 s | 4.3 to 7.2 s |

After the v3 scoring run, the Pinecone searches were parallelised: median retrieval time fell from 1.63 s to 0.88 s with identical top-4 results on 10 questions. End-to-end latency was not re-measured on the full sets.

## Run it

```bash
pip install -r requirements.txt -r eval/requirements-eval.txt
python eval/collect_traces.py --questions questions.jsonl --out traces.json   # add --sources book to compare
python eval/ragas_eval.py traces.json
python eval/answer_eval.py traces.json
python eval/guardrail_eval.py --llm
python eval/retrieval_eval.py        # book only, no keys
python eval/citation_eval.py         # book only
pytest tests
```

Saved runs: `traces_*.json` (answers and context), `ragas_traces_*.json`, `answers_traces_*.json`.

## Known limits

* **Small sets.** 68 answerable and 9 off-topic questions, 18 held-out guardrail messages. One question moves a score by 6 to 17 points.
* **No human review.** The source texts are published references, but an AI wrote the questions and judged the answers.
* **Optimistic where tuned.** The stress set was used to design v2.3. The hold-outs are the fairer signal, and they are tiny.
* **Low answer relevancy** on casual and short factual questions is partly a property of the metric.
* **One standing failure** (lay hold-out l03): a symptom list runs across a page break and the book is chunked per page.
* **One intermittent failure** seen once in 15 tries: a follow-up about avoiding ticks was declined.
* **Not tested:** long conversations, other languages, conflicts between the two sources, load, and clinical safety.
