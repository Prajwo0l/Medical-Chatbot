"""Retrieval evaluation for the medical RAG pipeline. Needs no API keys.

Rebuilds the indexing logic from store_index.py / src/helper.py (contextual
headers, 1200/400-char hierarchical chunks, bge-base-en-v1.5 embeddings) and
swaps Pinecone for an in-memory cosine index. Then measures, per question:

  page hit    - a retrieved chunk comes from the page holding the answer
  phrase hit  - a retrieved chunk contains the answer's key phrase (more robust,
                because other pages can also contain the answer)
  MRR         - reciprocal rank of the first chunk from the gold page

Stages (mirroring app.py, minus the LLM-based steps):
  dense        top-k semantic search (Pinecone retriever, k=10)
  dense+rerank dense top-10, cross-encoder rerank, keep top 3
  bm25-seed    BM25 over sentence windows built from the top-200 "medical" hits
               (exactly how app.py builds its BM25 index)
  hybrid       0.4 BM25 + 0.6 dense, weighted reciprocal-rank fusion
               (LangChain EnsembleRetriever; the multi-query step is skipped)

Run:  python eval/retrieval_eval.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT / "data" / "Medical_book.pdf"
CACHE = Path(__file__).resolve().parent / ".cache"
CACHE.mkdir(exist_ok=True)


def norm(s):
    return re.sub(r"\s+", " ", s.replace("-\n", "-").lower())


def load_pages():
    f = CACHE / "pages.json"
    if f.exists():
        return json.loads(f.read_text())
    pages = [(p.extract_text() or "") for p in PdfReader(PDF).pages]
    f.write_text(json.dumps(pages))
    return pages


def build_chunks(pages):
    """Same logic as add_contextual_headers + hierarchical_split."""
    parent_sp = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    child_sp = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    children = []
    for page_no, text in enumerate(pages):
        if not text.strip():
            continue
        headed = f"Source: Medical_book.pdf | Page: {page_no}\n\n" + text
        for parent in parent_sp.split_text(headed):
            for child in child_sp.split_text(parent):
                children.append({"text": child, "page": page_no})
    return children


def sentence_window(chunks, window=3):
    """Same logic as sentence_window_split in src/helper.py."""
    sp = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=0,
                                        separators=[". ", "! ", "? ", "\n"])
    sents = []
    for c in chunks:
        for s in sp.split_text(c["text"]):
            sents.append({"text": s, "page": c["page"]})
    out = []
    for i, s in enumerate(sents):
        lo, hi = max(0, i - window), min(len(sents), i + window + 1)
        out.append({"text": " ".join(x["text"] for x in sents[lo:hi]), "page": s["page"]})
    return out


def rrf(rankings, weights, c=60):
    """Weighted reciprocal-rank fusion, keyed by text (as EnsembleRetriever does)."""
    score, item = {}, {}
    for ranking, w in zip(rankings, weights):
        for r, it in enumerate(ranking, 1):
            score[it["text"]] = score.get(it["text"], 0) + w / (r + c)
            item[it["text"]] = it
    return [item[t] for t in sorted(score, key=score.get, reverse=True)]


def metrics(ranked, q):
    out = {}
    for k in (3, 10):
        top = ranked[:k]
        out[f"page@{k}"] = any(d["page"] == q["page"] for d in top)
        joined = norm(" ".join(d["text"] for d in top))
        out[f"phrase@{k}"] = any(p.lower() in joined for p in q["key_phrases"])
    out["rr"] = next((1 / r for r, d in enumerate(ranked[:10], 1) if d["page"] == q["page"]), 0.0)
    return out


def main():
    questions = [json.loads(l) for l in (Path(__file__).parent / "questions.jsonl").read_text().splitlines()]
    questions = [q for q in questions if q["answerable"]]

    pages = load_pages()
    chunks = build_chunks(pages)
    print(f"{len(pages)} pages -> {len(chunks)} child chunks")

    emb_model = SentenceTransformer("BAAI/bge-base-en-v1.5", device="mps")
    ef = CACHE / "child_embeddings.npy"
    if ef.exists() and len(np.load(ef)) == len(chunks):
        emb = np.load(ef)
    else:
        print("Embedding chunks (one-off, cached afterwards)...")
        emb = emb_model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True,
                               show_progress_bar=False)
        np.save(ef, emb)

    def dense(query, k=10):
        sims = emb @ emb_model.encode([query], normalize_embeddings=True)[0]
        return [chunks[i] for i in np.argsort(-sims)[:k]]

    # app.py: seed = similarity_search("medical", k=200), then sentence windows, then BM25
    seed = dense("medical", 200)
    windows = sentence_window(seed)
    bm25 = BM25Okapi([w["text"].lower().split() for w in windows])
    print(f"BM25 index built from {len(seed)} seed chunks -> {len(windows)} windows "
          f"covering {len({s['page'] for s in seed})} of {len(pages)} pages")

    def bm25_top(query, k=10):
        sc = bm25.get_scores(query.lower().split())
        return [windows[i] for i in np.argsort(-sc)[:k]]

    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="mps")

    def dense_rerank(query):
        cand = dense(query, 10)
        sc = reranker.predict([(query, d["text"]) for d in cand])
        return [cand[i] for i in np.argsort(-sc)]

    stages = {
        "dense": lambda q: dense(q, 10),
        "dense+rerank": dense_rerank,
        "bm25-seed": lambda q: bm25_top(q, 10),
        "hybrid": lambda q: rrf([bm25_top(q, 10), dense(q, 10)], [0.4, 0.6]),
    }

    results, per_q = {}, []
    for name, fn in stages.items():
        rows = [metrics(fn(q["question"]), q) for q in questions]
        results[name] = rows
    print(f"\n{len(questions)} answerable questions\n")
    print(f"{'stage':<14}{'page@3':>8}{'page@10':>9}{'phrase@3':>10}{'phrase@10':>11}{'MRR':>7}")
    for name, rows in results.items():
        m = lambda key: np.mean([r[key] for r in rows])
        print(f"{name:<14}{m('page@3'):>8.2f}{m('page@10'):>9.2f}{m('phrase@3'):>10.2f}"
              f"{m('phrase@10'):>11.2f}{m('rr'):>7.2f}")

    print("\nQuestions where dense top-10 missed the gold page:")
    for q, r in zip(questions, results["dense"]):
        if not r["page@10"]:
            print(f"  {q['id']} (page {q['page']}): {q['question']}")
    out = {n: [{**r, "id": q["id"]} for q, r in zip(questions, rows)] for n, rows in results.items()}
    (Path(__file__).parent / "retrieval_results.json").write_text(json.dumps(out, indent=1))
    print("\nPer-question results saved to eval/retrieval_results.json")


if __name__ == "__main__":
    sys.exit(main())
