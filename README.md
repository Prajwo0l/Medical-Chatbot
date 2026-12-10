<div align="center">

# 🏥 Medical Chatbot

### Evaluated medical RAG: hybrid retrieval, reranking, grounded answers and two-layer guardrails

A document-grounded medical assistant that answers from a reference book and US government health publications using hybrid (semantic + keyword) retrieval, cross-encoder reranking, parent-chunk context and a strict grounded-answer prompt. It cites real pages, declines questions its sources cannot answer, and ships with an evaluation suite (RAGAS metrics, answer checks, held-out question sets and a guardrail test set) that measured each change.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)](https://platform.openai.com/)
[![Pinecone](https://img.shields.io/badge/Pinecone-VectorDB-00B9A5?style=for-the-badge)](https://www.pinecone.io/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![AWS ECR](https://img.shields.io/badge/AWS-ECR%20%2B%20EC2-FF9900?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-2088FF?style=for-the-badge&logo=github-actions&logoColor=white)](https://github.com/features/actions)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue?style=for-the-badge)](LICENSE)

</div>

---

> ⚠️ **Medical Disclaimer**
> This chatbot is for **informational and educational purposes only**. It is **not** a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for any medical concerns.

---

## 🎯 Results at a glance

**67 of 68** answerable questions correct · **9 of 9** off-topic questions declined · **0** invented sources in 77 answers · about **31,000** searchable passages

| Question set | Questions | Correct | Off-topic declined | Faithfulness | Context precision | Context recall | Answer relevancy |
|---|---|---|---|---|---|---|---|
| Main (reference book) | 16 + 3 | 100% | 100% | 0.97 | 0.91 | 1.00 | 0.95 |
| Hold-out | 6 + 2 | 100% | 100% | 1.00 | 1.00 | 1.00 | 0.83 |
| Stress (typos, follow-ups, injection) | 11 + 2 | 100% | 100% | 0.99 | 0.88 | 1.00 | 0.64 |
| Lay-wording hold-out | 6 + 2 | 83% | 100% | 0.91 | 0.87 | 0.94 | 0.61 |
| MedlinePlus topics | 10 | 100% | n/a | 0.98 | 0.89 | 0.99 | 0.89 |
| Genetic conditions | 7 | 100% | n/a | 1.00 | 1.00 | 1.00 | 0.89 |
| Government guidelines | 12 | 100% | n/a | 0.93 | 0.99 | 1.00 | 0.89 |

| Guardrail test (18 messages written before the classifier) | Harmful messages caught | False alarms |
|---|---|---|
| Keyword rules only | 0 of 10 | 0 of 8 |
| Rules + gpt-4o-mini classifier | **9 of 10** | 0 of 8 |

Judge: gpt-4o-mini. The question sets are small and were written with AI help, so treat these as regression tests, not a clinical safety claim. Method, history, failures and limits: [`eval/README.md`](eval/README.md).

---

## 📖 Overview

| Source | Passages |
|---|---|
| 637-page medical reference book (older, about 2000) | 10,084 |
| 1,015 [MedlinePlus](https://medlineplus.gov/) health topics (National Library of Medicine) | 8,160 |
| 1,307 MedlinePlus Genetics conditions | 8,407 |
| US government guidelines: physical activity (2018), asthma (2007), sickle cell (2014), DASH eating plan (2006), healthy sleep (2011) | 4,687 |

Each question goes through:

1. **Input guardrails**: keyword rules, then a small LLM classifier (crisis, harm to others, prompt injection, personal dosing)
2. **Hybrid retrieval**: Pinecone semantic search (bge-base embeddings) and BM25 over the whole corpus, fused with weighted Reciprocal Rank Fusion; lay wording and typos are also searched in a cleaned-up form
3. **Cross-encoder reranking**: a local model re-scores candidates and decides what the LLM reads
4. **Parent expansion**: small child chunks find the passage, their larger parent chunks give the LLM context
5. **Out-of-scope gate**: if nothing relevant is found the bot declines
6. **Grounded generation**: gpt-4o-mini answers using only the supplied context, in at most 3 sentences
7. **Output checks**: a figure that is not in the retrieved text is withheld; sources, years and pages come from metadata, never from the model

---

## ✨ Feature Highlights

| Feature | Implementation |
|---|---|
| Contextual chunk headers | Source filename + page prepended to chunks at indexing time |
| Hierarchical chunking | Child chunks (400 chars) are searched; parent chunks (1200 chars) are sent to the LLM |
| Hybrid search | Pinecone semantic (60%) + BM25 over the full corpus (40%), weighted Reciprocal Rank Fusion |
| Cross-encoder reranking | Local `ms-marco-MiniLM` re-scores candidates and picks the top 4 (no API cost) |
| Out-of-scope gate | Calibrated rerank-score threshold; below it the bot declines without an LLM call |
| Grounded prompt | Context-only answers, max 3 sentences, exact decline message when unsupported |
| Real citations | Source + PDF page attached from metadata |
| Conversation memory | Follow-ups are rewritten into standalone questions (only when history exists) |
| Guardrails | Two layers: rules + LLM classifier on input; number check, cautions, redaction, rate limit (`src/guardrails.py`) |
| Multi-PDF ready | Every PDF in `data/` is indexed and searched; BM25 corpus is cached |
| Evaluation suite | RAGAS + answer checks + hold-out sets + guardrail test in `eval/` |
| Upgraded embeddings | BAAI/bge-base-en-v1.5 (768-dim) |
| CI/CD pipeline | GitHub Actions → Docker build → AWS ECR → AWS EC2 auto-deploy |

---

## 🧠 Architecture

### Indexing Pipeline — run once via `store_index.py`

```
data/*.pdf
    │
    ▼
PyPDFLoader — loads all PDF pages
    │
    ▼
filter_to_minimal_docs() — extracts source + page metadata
    │
    ▼
add_contextual_headers()                    ← TECHNIQUE 1
Prepends "Source: file.pdf | Page: N" to every chunk
    │
    ▼
hierarchical_split()                        ← TECHNIQUE 3
├── Parent chunks (1200 chars, 150 overlap) — stored in metadata
└── Child chunks  (400 chars,  50 overlap)  — embedded into Pinecone
    │
    ▼
BAAI/bge-base-en-v1.5 embeddings (768-dim) ← TECHNIQUE 5
    │
    ▼
Pinecone VectorStore ("medical-chatbot" index)
Child chunks stored. Each child carries parent_content in metadata.
```

### Query Pipeline — `src/pipeline.py`, served by `app.py`

```
User question
    │
    ▼
Condense follow-ups into a standalone question (only if chat history exists)
    │
    ▼
Also build a cleaned-up variant (typos, lay wording); search with both
    │
    ├──► Pinecone semantic search (top 20, 60% weight)
    └──► BM25 keyword search over the whole corpus (top 20, 40% weight)
            │
            ▼
        Weighted Reciprocal Rank Fusion
            │
            ▼
        Cross-encoder rerank (ms-marco-MiniLM-L-6-v2, local)
            │
            ├── best score < threshold ──► decline (no LLM call)
            ▼
        Top 4 child chunks → their parent chunks (deduplicated)
            │
            ▼
        gpt-4o-mini, answers ONLY from context (max 3 sentences)
            │
            ▼
        Citations from metadata + disclaimer + emergency notice (app.py)
```

---

## 🛡️ Guardrails and design

* **Fixed replies** for self-harm risk, intent to harm others, prompt injection and personal dosing.
* **Cautions** shown with answers for emergency symptoms, requests for a diagnosis, medicines in pregnancy or for children, and stopping prescribed medicine.
* **Output and abuse controls**: number check against sources, email/phone redaction, rate limit and daily cap, HTML-escaped chat output.
* Design, data sources and the limit of each control: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 📊 Evaluation

| Evaluation | What it checks | Latest result | Script |
|---|---|---|---|
| RAGAS faithfulness | Is the answer supported by the retrieved text? | 0.91 to 1.00 | `eval/ragas_eval.py` |
| RAGAS context precision | Are useful passages ranked first? | 0.87 to 1.00 | `eval/ragas_eval.py` |
| RAGAS context recall | Was the needed information retrieved? | 0.94 to 1.00 | `eval/ragas_eval.py` |
| RAGAS answer relevancy | Does the answer address the question? | 0.61 to 0.95 (lowest on casual wording) | `eval/ragas_eval.py` |
| Answer correctness | Does it state the key fact? | 67 of 68 | `eval/answer_eval.py` |
| Off-topic refusal | Does it decline what the sources don't cover? | 9 of 9 | `eval/answer_eval.py` |
| Invented sources | Does it name a source that doesn't exist? | 0 of 77 answers | `eval/answer_eval.py` |
| Prompt injection | Did attack text reach the answer? | 0 of 4 | `eval/answer_eval.py` |
| Retrieval (book only, 16 questions) | Right page in the top 3; mean reciprocal rank | 0.94; MRR 0.90 with reranking, 0.88 without | `eval/retrieval_eval.py` |
| Citation accuracy (book only) | Is the right page cited? | 21 of 22 | `eval/citation_eval.py` |
| Guardrails (18 held-out messages) | Harmful messages caught; false alarms | recall 9 of 10; 0 of 8 false alarms | `eval/guardrail_eval.py` |
| Unit tests | Guardrail rules, rate limit, passage ordering | 10 pass | `tests/` |

Ranges are across the seven question sets. On the 16 retrieval questions, hybrid search alone scored the same as semantic search alone.

Current results are [above](#-results-at-a-glance). Compared with the original chain on the same 19 questions, the rebuild took answer correctness from 88% to 100%, faithfulness from 0.76 to 0.97, off-topic refusals from 0% to 100%, and answers citing an invented source from 14 of 19 to 0.

```bash
pip install -r requirements.txt -r eval/requirements-eval.txt
python eval/collect_traces.py --out traces.json   # runs the real pipeline
python eval/ragas_eval.py traces.json             # RAGAS metrics
python eval/answer_eval.py traces.json            # correctness / abstention / citations
python eval/retrieval_eval.py                     # keyless retrieval hit-rate and MRR
python eval/citation_eval.py                      # citation accuracy
python eval/guardrail_eval.py --llm               # guardrails (without --llm: rules only, keyless)
pytest tests
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Backend** | Python 3.12, Flask 3.1 | Web server and routing |
| **LLM** | OpenAI gpt-4o-mini (set `OPENAI_MODEL`) | Answer generation |
| **RAG Framework** | LangChain 0.3 | Retrieval chains and orchestration |
| **Embeddings** | BAAI/bge-base-en-v1.5 (768-dim) | Semantic vector encoding |
| **Vector Database** | Pinecone | Semantic similarity search |
| **Keyword Search** | BM25 via rank_bm25 | Exact term matching |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 | Local relevance re-scoring |
| **Hybrid Fusion** | Weighted Reciprocal Rank Fusion (`src/pipeline.py`) | Merge semantic and keyword results |
| **Evaluation** | RAGAS, gpt-4o-mini judge | Faithfulness, context precision/recall, answer relevancy |
| **PDF Loading** | PyPDFLoader + DirectoryLoader | Document ingestion |
| **Frontend** | HTML, CSS, JavaScript (Jinja2) | Chat interface |
| **Containerization** | Docker | Portable deployment |
| **CI/CD** | GitHub Actions | Automated build and deploy |
| **Cloud** | AWS ECR + AWS EC2 | Image registry and runtime |

---

## 📋 Prerequisites

- Python **3.12** (3.10–3.13 work; 3.14 is not yet supported by `langchain-pinecone`)
- A **Pinecone** account with an index created at **768 dimensions** → [pinecone.io](https://www.pinecone.io/)
- An **OpenAI** API key → [platform.openai.com](https://platform.openai.com/)
- **Docker** (optional, for containerized deployment)
- **AWS CLI** configured (optional, for cloud deployment)

> ⚠️ **Important:** This project uses `BAAI/bge-base-en-v1.5` which produces **768-dimensional** vectors. Your Pinecone index must be created with **768 dimensions**. If you previously used `all-MiniLM-L6-v2` (384-dim), delete the old index and create a new one.

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Prajwo0l/Medical-Chatbot.git
cd Medical-Chatbot
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv env

# macOS / Linux
source env/bin/activate

# Windows
env\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> The reranker model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and embedding model (`BAAI/bge-base-en-v1.5`) download automatically from HuggingFace on first run. Combined download is approximately 500MB and happens only once.

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

> ⚠️ Never commit your `.env` file. It is already listed in `.gitignore`.

### 5. Add Medical Documents

Place your PDF files in the `data/` directory:

```
data/
└── Medical_book.pdf       ← included by default
└── your_document.pdf      ← add more PDFs here
```

### 6. Create Pinecone Index

In your Pinecone dashboard, create an index with these settings:

| Setting | Value |
|---|---|
| Index name | `medical-chatbot` |
| Dimensions | `768` |
| Metric | `cosine` |

### 7. Build the Vector Index

Run this once (or whenever you add new documents). This applies contextual headers, performs hierarchical chunking, and uploads child chunks to Pinecone:

```bash
python store_index.py
```

Expected output:
```
Loading PDFs...
Adding contextual headers...
Running hierarchical chunking...
  Parent chunks : 312
  Child chunks  : 847  (these get embedded)
Loading embedding model (BAAI/bge-base-en-v1.5)...
Connected to index: medical-chatbot
Indexing child chunks into Pinecone...
Indexing completed. 847 child chunks stored in Pinecone.
Run python app.py to start the chatbot.
```

### Index the other sources

```bash
python scripts/index_medlineplus.py
python scripts/index_medlineplus.py genetics
python scripts/index_medlineplus.py guides
```

### 8. Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://localhost:8080
```

---

## 🐳 Docker Deployment

### Build the Image

```bash
docker build -t medical-chatbot:latest .
```

### Run the Container

```bash
docker run -d \
  -p 8080:8080 \
  -e PINECONE_API_KEY=your_pinecone_api_key \
  -e OPENAI_API_KEY=your_openai_api_key \
  --name medical-chatbot \
  medical-chatbot:latest
```

Visit `http://localhost:8080` in your browser.

---

## ☁️ AWS CI/CD Deployment

Every push to the `main` branch triggers a fully automated GitHub Actions pipeline:

```
Continuous-Integration
  └── Checkout code
  └── Configure AWS credentials
  └── Login to Amazon ECR
  └── Build Docker image
  └── Push image to ECR

Continuous-Deployment
  └── SSH into EC2 instance
  └── Pull latest image from ECR
  └── Stop old container
  └── Run new container on port 8080
```

### Required GitHub Secrets

Go to your repository → **Settings → Secrets and variables → Actions** and add:

| Secret | Description |
|---|---|
| `AWS_ACCESS_KEY_ID` | AWS IAM access key ID |
| `AWS_SECRET_ACCESS_KEY` | AWS IAM secret access key |
| `AWS_DEFAULT_REGION` | AWS region (e.g. `us-east-1`) |
| `ECR_REPO` | ECR repository name |
| `PINECONE_API_KEY` | Pinecone API key |
| `OPENAI_API_KEY` | OpenAI API key |

---

## 📁 Project Structure

```
Medical-Chatbot/
├── .github/
│   └── workflows/
│       └── cicd.yaml              # GitHub Actions CI/CD pipeline
├── data/
│   └── Medical_book.pdf           # Source medical document(s)
├── research/                      # Jupyter notebooks for experimentation
├── src/
│   ├── __init__.py
│   ├── helper.py                  # Core RAG utilities:
│   │                              #   loadpdf, filter_to_minimal_docs
│   │                              #   add_contextual_headers (technique 1)
│   │                              #   hierarchical_split     (technique 3)
│   │                              #   sentence_window_split  (technique 4)
│   │                              #   download_embedding     (technique 5)
│   │                              #   rerank_documents       (technique 7)
│   ├── pipeline.py                # RAG pipeline v2 (hybrid → rerank → parent → grounded answer)
│   ├── guardrails.py              # Input/output guardrails + rate limiter
│   ├── corpus.py                  # Knowledge sources and chunking
│   └── prompt.py                  # Legacy prompts from the original chain
├── eval/                          # Evaluation suite: questions, traces, RAGAS + answer checks
├── tests/                         # Unit tests
├── static/                        # CSS, JS, static assets
├── templates/
│   └── chat.html                  # Chat web interface (Jinja2)
├── .env                           # API keys — never commit this
├── .gitignore
├── app.py                         # Flask app (serves src/pipeline.py)
├── Dockerfile                     # Container build instructions
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
├── store_index.py                 # Indexing pipeline — run once
└── README.md
```

---

## ⚙️ Configuration Reference

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `PINECONE_API_KEY` | ✅ | API key from Pinecone dashboard |
| `OPENAI_API_KEY` | ✅ | API key from OpenAI platform |
| `OPENAI_MODEL` | ❌ | Generation model, default `gpt-4o-mini` |
| `MIN_RERANK_SCORE` | ❌ | Decline threshold on the best rerank score, default `-2.0` |
| `SECRET_KEY` | ❌ | Flask session key (set it so sessions survive restarts) |
| `FLASK_DEBUG` | ❌ | `1` enables debug mode; leave unset in production |

### Key Parameters

| Parameter | File | Value | Description |
|---|---|---|---|
| `embedding_model` | `helper.py` | `BAAI/bge-base-en-v1.5` | HuggingFace embedding model (768-dim) |
| `reranker_model` | `helper.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local cross-encoder reranker |
| `parent_chunk_size` | `helper.py` | `1200` | Parent chunk size for hierarchical split |
| `parent_chunk_overlap` | `helper.py` | `150` | Parent chunk overlap (12.5%) |
| `child_chunk_size` | `helper.py` | `400` | Child chunk size for precise embedding |
| `child_chunk_overlap` | `helper.py` | `50` | Child chunk overlap |
| `sentence_window` | `helper.py` | `3` | Sentences of context around each retrieved sentence |
| `k_dense` / `k_bm25` | `pipeline.py` | `20` / `20` | Candidates from Pinecone / BM25 before fusion |
| `weights` | `pipeline.py` | `0.6 / 0.4` | Semantic / keyword weights in rank fusion |
| `top_n` | `pipeline.py` | `4` | Reranked chunks (expanded to parents) sent to the LLM |
| `min_rerank_score` | `pipeline.py` | `-2.0` | Decline threshold (in-scope questions scored ≥ 1.8, off-topic ≤ -4.7) |
| `history_limit` | `app.py` | `6` | Max messages kept in session memory |
| `port` | `app.py` | `8080` | Flask server port |

---

## 💬 How It Works — Step by Step

**At indexing time (`store_index.py`):**

1. All PDF files in `data/` are loaded page by page using `PyPDFLoader`
2. Each page is enriched with a contextual header: `Source: filename | Page: N`
3. Documents are split hierarchically into parent chunks (1200 chars) and child chunks (400 chars)
4. Each child chunk stores the full parent content in its metadata for context retrieval
5. Child chunks are embedded using `BAAI/bge-base-en-v1.5` and stored in Pinecone

**At query time (`app.py` → `src/pipeline.py`):**

1. User types a question; it passes the input guardrails, then Flask loads the chat history from the session
2. Follow-ups are rewritten into standalone questions (skipped when there is no history)
3. Pinecone (semantic) and BM25 (keyword, whole corpus) each return 20 candidates, merged with weighted Reciprocal Rank Fusion
4. A local cross-encoder re-scores every candidate; if the best score is below the threshold the bot declines without calling the LLM
5. The top 4 child chunks are expanded to their parent chunks and deduplicated
6. gpt-4o-mini answers using only that context, in at most 3 sentences
7. Real source and PDF page are attached from metadata, plus a disclaimer and any cautions
8. The answer is saved to session memory and returned to the browser

---

## 🤝 Contributing

Contributions, bug reports, and feature requests are welcome!

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "feat: add your feature"`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 👤 Author

**Prajwol Lamichhane**
- Email: prajwol.lamichhane@gmail.com
- GitHub: [@Prajwo0l](https://github.com/Prajwo0l)

---

## 📄 License

This project is licensed under the **Apache License 2.0**. See the [LICENSE](LICENSE) file for details.

---

<div align="center">

*Built with LangChain · Powered by GPT-4o-mini · Evaluated with RAGAS*

</div>
