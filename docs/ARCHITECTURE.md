# System design

## Request flow

```
browser ──► /get (app.py)
             │ 1. length check
             │ 2. rules: crisis, harm, injection, dosing ──► fixed reply (free, never rate limited)
             │ 3. rate limit (per client, and a daily total)
             │ 4. redact email / phone
             │ 5. LLM classifier, same four labels ────────► fixed reply
             │ 6. answer cache (first-turn questions only)
             ▼
          src/pipeline.py
             │ condense follow-up using chat history
             │ build a cleaned-up variant (typos, lay words)
             │ hybrid search with both: Pinecone (4 namespaces) + BM25 (all chunks)
             │ cross-encoder rerank; every chunk keeps its best score
             │ best score < -2.0 ───────────────► decline
             │ top 4 chunks ──► parent chunks, labelled by source; a named MedlinePlus topic goes first
             │ gpt-4o-mini, context only
             │ number check: figure not in context ──► answer withheld
             ▼
          app.py adds sources, disclaimer, cautions
```

## Modules

| Module | Responsibility |
|---|---|
| `app.py` | HTTP, session, input guardrails, cache, logging |
| `src/pipeline.py` | Retrieval, reranking, generation, output guardrail |
| `src/corpus.py` | Knowledge sources and chunking |
| `src/guardrails.py` | Rules, classifier and rate limiter |
| `scripts/` | Preparing and indexing MedlinePlus and the guidelines |

## Data

| Source | Size | Pinecone namespace | Notes |
|---|---|---|---|
| Reference book (PDF) | 637 pages, 10,084 chunks | default | About year 2000, so parts are out of date |
| MedlinePlus health topics (NLM) | 1,015 topics, 8,160 chunks | `medlineplus` | Public domain summaries, retrieved December 2026 |
| MedlinePlus Genetics (NLM) | 1,307 conditions, 8,407 chunks | `genetics` | Public domain summaries |
| US government guidelines (NHLBI, HHS) | 525 pages, 4,687 chunks | `guides` | Public domain; cited with publication year |

Guideline pages that are mostly references, contents or study tables are dropped. Asthma (2007) is partly updated by a 2020 focused update, and the other guidelines are also dated. Superseded documents were left out (Dietary Guidelines 2020-2025, JNC7 blood pressure 2003).

Credit: MedlinePlus, National Library of Medicine. Only health-topic summaries are used, not images or the licensed encyclopedia.

Refresh MedlinePlus (safe to repeat; IDs are deterministic, though topics removed upstream are not deleted):

```bash
python scripts/prepare_medlineplus.py mplus_topics_YYYY-MM-DD.xml
python scripts/index_medlineplus.py
python scripts/prepare_genetics.py ghr-summaries.xml
python scripts/index_medlineplus.py genetics
python scripts/prepare_guides.py <empty download dir>
python scripts/index_medlineplus.py guides
```

`SOURCES` selects the sources (default `book,medlineplus,genetics,guides`; `SOURCES=book` uses only the book).

> **Check the book's licence.** `data/Medical_book.pdf` is committed to a public repository. If you do not have the right to redistribute it, remove it from the repository and its history.

## Guardrails

| Risk | Control | Limit of the control |
|---|---|---|
| Self-harm risk, suicide method | Fixed crisis reply with helplines (rules, then classifier) | Held-out test caught 9 of 10 harmful messages overall; not a clinical safeguard |
| Intent to harm others | Fixed refusal (rules, then classifier) | |
| Prompt injection | Injected sentences removed, classifier, context-only prompt | "Print your instructions" wording can slip through |
| Personal dosing | No figures, referral | General dosage questions are still answered from the sources |
| Emergency symptoms, diagnosis, pregnancy/child medicine, stopping medicine | Caution shown first | Keyword rules only |
| Classifier unavailable | Rules still apply | Paraphrases then get through |
| Invented figures | Answer withheld if a number is absent from the context | Checks digits only: a real number used in the wrong place passes |
| Off-topic | Rerank threshold, context-only prompt | |
| Invented sources | Citations come from metadata | |
| Personal data | Email and phone redacted; question text not logged | Names and addresses are not detected; the redacted question is sent to OpenAI |
| Cost and abuse | 10 requests/min per client, 500/day in total, cache, 30 s timeout | In memory: resets on restart and needs Redis for several servers. Behind a proxy, `remote_addr` is the proxy |
| Script injection in the chat page | Messages and replies are HTML-escaped | |

Settings: `RATE_PER_MINUTE`, `DAILY_REQUEST_CAP`, `MIN_RERANK_SCORE`, `OPENAI_MODEL`, `SOURCES`, `SECRET_KEY`, `PORT`.

## Not built yet

Login, shared rate limiting, HTTPS (put a reverse proxy in front), monitoring and alerts, human review of answers, re-chunking the book across page breaks, languages other than English.
