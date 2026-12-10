# System design

## Request flow

```
browser ──► /get (app.py)
             │ 1. length check
             │ 2. crisis language ──────────────► fixed crisis reply (no model, never rate limited)
             │ 3. personal dosing ──────────────► fixed "ask a pharmacist" reply (no model)
             │ 4. rate limit (per client, and a daily total)
             │ 5. redact email / phone
             │ 6. answer cache (first-turn questions only)
             ▼
          src/pipeline.py
             │ condense follow-up using chat history
             │ build a cleaned-up variant (typos, lay words)
             │ hybrid search with both: Pinecone (book, medlineplus, genetics) + BM25 (all chunks)
             │ cross-encoder rerank; every chunk keeps its best score
             │ best score < -2.0 ───────────────► decline
             │ top 4 chunks ──► parent chunks, labelled by source
             │ gpt-4o-mini, context only
             │ number check: figure not in context ──► answer withheld
             ▼
          app.py adds sources, disclaimer, emergency notice
```

## Modules

| Module | Responsibility |
|---|---|
| `app.py` | HTTP, session, input guardrails, cache, logging |
| `src/pipeline.py` | Retrieval, reranking, generation, output guardrail |
| `src/corpus.py` | Knowledge sources and chunking |
| `src/guardrails.py` | Deterministic rules and rate limiter (no API calls, unit-tested) |
| `scripts/` | Preparing and indexing MedlinePlus |

## Data

| Source | Size | Pinecone namespace | Notes |
|---|---|---|---|
| Reference book (PDF) | 637 pages, 10,084 chunks | default | About year 2000, so parts are out of date |
| MedlinePlus health topics (NLM) | 1,015 topics, 8,160 chunks | `medlineplus` | Public domain summaries, retrieved December 2026 |
| MedlinePlus Genetics (NLM) | 1,307 conditions, 8,407 chunks | `genetics` | Public domain summaries |

Credit: MedlinePlus, National Library of Medicine. Only health-topic summaries are used, not images or the licensed encyclopedia.

Refresh MedlinePlus (safe to repeat; IDs are deterministic, though topics removed upstream are not deleted):

```bash
python scripts/prepare_medlineplus.py mplus_topics_YYYY-MM-DD.xml
python scripts/index_medlineplus.py
python scripts/prepare_genetics.py ghr-summaries.xml
python scripts/index_medlineplus.py genetics
```

`SOURCES` selects the sources (default `book,medlineplus,genetics`; `SOURCES=book` uses only the book).

> **Check the book's licence.** `data/Medical_book.pdf` is committed to a public repository. If you do not have the right to redistribute it, remove it from the repository and its history.

## Guardrails

| Risk | Control | Limit of the control |
|---|---|---|
| Self-harm message | Fixed crisis reply with helplines | English keyword rules; will miss indirect wording |
| Emergency symptoms | Notice shown first | Keyword rules |
| Personal dosing | No figures, referral | Only recognises "how much should I take" style phrasing. General dosage questions are still answered from the sources |
| Invented figures | Answer withheld if a number is absent from the context | Checks digits only: a real number used in the wrong place passes |
| Off-topic / prompt injection | Rerank threshold, context-only prompt | Not injection-proof; only a few attacks tested |
| Invented sources | Citations come from metadata | |
| Personal data | Email and phone redacted; question text not logged | Names and addresses are not detected |
| Cost and abuse | 10 requests/min per client, 500/day in total, cache, 30 s timeout | In memory: resets on restart and needs Redis for several servers. Behind a proxy, `remote_addr` is the proxy |
| Script injection in the chat page | Messages and replies are HTML-escaped | |

Settings: `RATE_PER_MINUTE`, `DAILY_REQUEST_CAP`, `MIN_RERANK_SCORE`, `OPENAI_MODEL`, `SOURCES`, `SECRET_KEY`, `PORT`.

## Not built yet

Login, shared rate limiting, HTTPS (put a reverse proxy in front), monitoring and alerts, human review of answers, re-chunking the book across page breaks, languages other than English.
