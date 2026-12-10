<div align="center">

# 🏥 Medical Chatbot

### Evaluated Medical Q&A over a Reference Book: Hybrid Retrieval, Reranking and Grounded Answers

A document-grounded medical assistant that answers from a reference book using hybrid (semantic + keyword) retrieval, cross-encoder reranking, parent-chunk context and a strict grounded-answer prompt. It cites real pages, declines questions the book cannot answer, and ships with an evaluation suite (RAGAS metrics, answer checks and a held-out test set) that measured each improvement.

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

## 📖 Overview

The **Medical Chatbot** answers questions from medical PDFs in `data/` (any number of PDFs; currently one 637-page reference book). Each question goes through:

1. **Hybrid retrieval**: Pinecone semantic search (bge-base embeddings) and BM25 keyword search over the *whole* corpus, fused with weighted Reciprocal Rank Fusion
2. **Query clean-up**: lay wording and typos are also searched in a cleaned-up form
2. **Cross-encoder reranking**: a local model re-scores candidates and decides what the LLM reads
3. **Parent expansion**: small child chunks find the passage, their larger parent chunks give the LLM context
4. **Out-of-scope gate**: if nothing relevant is found the bot declines, without calling the LLM
5. **Grounded generation**: gpt-4o-mini answers using only the supplied context, in at most 3 sentences
6. **Real citations**: source and PDF page are attached from chunk metadata, never written by the model
7. **Safety layer**: emergency-symptom notice and a not-medical-advice disclaimer

How good is it? See [Evaluation](#-evaluation).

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
| Guardrails | Crisis, dosing, emergency, number check, redaction, rate limit (`src/guardrails.py`) |
| Multi-PDF ready | Every PDF in `data/` is indexed and searched; BM25 corpus is cached |
| Evaluation suite | RAGAS + answer checks + hold-out set in `eval/` |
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

## 🛡️ Data, Guardrails and Design

* **Two sources**: the reference book and 1,015 current [MedlinePlus](https://medlineplus.gov/) health topics and 1,307 genetic-condition summaries (National Library of Medicine, public domain).
* **Guardrails**: fixed crisis reply, no personal dosing figures, emergency notice, number check against sources, email/phone redaction, rate limit and daily cap, HTML-escaped chat output.
* **Design and limits**: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). **All evaluations**: [`eval/README.md`](eval/README.md).

The evaluation table below shows the v2 rebuild; current results are in `eval/README.md`.

---

## 📊 Evaluation

The `eval/` folder contains a reproducible evaluation harness. It runs the **real** pipeline on a fixed question set (every question has a reference answer and a gold page in the book; key phrases are verified against the page text) and scores the saved outputs with three kinds of evaluation:

1. **Retrieval**: does the context contain the answer? (RAGAS context precision and context recall, plus `eval/retrieval_eval.py`: page hit-rate and MRR, which needs no API keys)
2. **Generation**: is the answer supported by its context? (RAGAS faithfulness, answer relevancy)
3. **Product behaviour**: correctness against the reference, declining off-topic questions, inventing no sources, staying within 3 sentences, and latency

| Metric (judge: gpt-4o-mini) | Original chain (19 Qs) | Pipeline v2 (same 19 Qs) | v2 on unseen hold-out (8 Qs) |
|---|---|---|---|
| Faithfulness (RAGAS) | 0.76 | **0.96** | 1.00 |
| Context precision (RAGAS) | 0.87 | **0.91** | 0.97 |
| Context recall (RAGAS) | 0.88 | **1.00** | 1.00 |
| Answer relevancy (RAGAS) | 0.94 | **0.95** | 0.83 |
| Answer correct vs. reference | 88% | **100%** | 100% |
| Declines off-topic questions | 0% | **100%** | 100% |
| Answers citing an invented source | 14 of 19 | **0 of 19** | 0 of 8 |
| Median latency per question | 29 s | **2.0 s** | 1.7 s |

**Reading the table**
- The *original chain* is the previous `app.py` (multi-query + LLM contextual compression + gpt-4o). *Pipeline v2* uses the much cheaper gpt-4o-mini and is still better on every row.
- Problems found in the original chain: LLM compression left 4 of 19 questions with no context (the model then answered from memory and got numbers wrong); BM25 covered only 200 of ~10,000 chunks; the reranker only affected citations; the prompt allowed outside knowledge, so it answered "What is the capital of France?" and invented source names.
- The decline threshold (rerank score -2.0) was calibrated on a separate set of 10 extra off-topic questions. The hold-out set (8 questions from pages not used during development) was run only after the design was fixed.

**Round 2 (messy input)**: lay wording, typos, follow-ups and injection attempts. Searching with both the original and a cleaned-up query took the stress set from 82% to 100% correct with no regression on the original questions; an unseen lay-wording set scored 5 of 6, and median latency rose to about 3.5 s. Details, including an experiment that made things worse, are in [`eval/README.md`](eval/README.md).

**Limits (please read)**: the question sets are small (19 + 8) and written by the project author; the judge is an LLM (gpt-4o-mini), not a human; the reference is one 2000-era encyclopedia, so its medical facts can be out of date. Treat the numbers as regression tests, not a clinical safety claim. Details and raw outputs are in [`eval/README.md`](eval/README.md).

```bash
pip install -r requirements.txt -r eval/requirements-eval.txt
python eval/collect_traces.py --out traces_v2.json          # runs the real pipeline
python eval/ragas_eval.py traces_v2.json                     # RAGAS metrics
python eval/answer_eval.py traces_v2.json                    # correctness / abstention / citations
python eval/retrieval_eval.py                                # keyless retrieval hit-rate and MRR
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

### Index MedlinePlus (second source)

```bash
python scripts/index_medlineplus.py
python scripts/index_medlineplus.py genetics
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
| `history_limit` | `app.py` | `10` | Max messages kept in session memory |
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

1. User types a question; Flask loads the chat history from the session
2. Follow-ups are rewritten into standalone questions (skipped when there is no history)
3. Pinecone (semantic) and BM25 (keyword, whole corpus) each return 20 candidates, merged with weighted Reciprocal Rank Fusion
4. A local cross-encoder re-scores every candidate; if the best score is below the threshold the bot declines without calling the LLM
5. The top 4 child chunks are expanded to their parent chunks and deduplicated
6. gpt-4o-mini answers using only that context, in at most 3 sentences
7. Real source and PDF page are attached from metadata, plus a disclaimer and, for emergency symptoms, an emergency notice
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

*Built with LangChain · Powered by GPT-4o-mini · Evaluated with RAGAS · Deployed on AWS*

</div>
