"""Knowledge sources. Each one yields child chunks (searched) carrying their parent chunk (read by the LLM).

  book         PDFs in data/, indexed by store_index.py into the default Pinecone namespace
  medlineplus  data/medlineplus.jsonl (public-domain NLM health-topic summaries),
               indexed by scripts/index_medlineplus.py into the "medlineplus" namespace
  genetics     data/genetics.jsonl (public-domain MedlinePlus Genetics condition summaries),
               indexed by scripts/index_medlineplus.py genetics
  guides       data/guides.jsonl (pages of public-domain US government guidelines),
               indexed by scripts/index_medlineplus.py guides
"""
import hashlib
import json
import pickle
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.helper import add_contextual_headers, filter_to_minimal_docs, hierarchical_split, loadpdf

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache"
MEDLINEPLUS_FILE = DATA_DIR / "medlineplus.jsonl"
GENETICS_FILE = DATA_DIR / "genetics.jsonl"
GUIDES_FILE = DATA_DIR / "guides.jsonl"
NAMESPACES = {"book": "", "medlineplus": "medlineplus", "genetics": "genetics", "guides": "guides"}


def book_chunks():
    """Same functions as store_index.py, so the text matches Pinecone. Cached: parsing takes ~30 s."""
    CACHE_DIR.mkdir(exist_ok=True)
    sig = "|".join(f"{p.name}:{p.stat().st_size}" for p in sorted(DATA_DIR.glob("**/*.pdf")))
    cache = CACHE_DIR / f"book_{hashlib.md5(sig.encode()).hexdigest()}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    docs = add_contextual_headers(filter_to_minimal_docs(loadpdf(str(DATA_DIR))))
    _, children = hierarchical_split(docs)
    cache.write_bytes(pickle.dumps(children))
    return children


def medlineplus_chunks(path=MEDLINEPLUS_FILE, prefix="mplus"):
    parent_sp = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    child_sp = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        for i, parent in enumerate(parent_sp.split_text(t["text"])):
            for j, child in enumerate(child_sp.split_text(parent)):
                # The topic title goes into every chunk: "How is it treated?" is useless without it.
                out.append(Document(page_content=f"{t['title']}\n{child}", metadata={
                    "id": f"{prefix}-{t['id']}-{i}-{j}", "doc_type": "medlineplus", "title": t["title"],
                    "url": t["url"], "retrieved": t["retrieved"], "source": "MedlinePlus",
                    "parent_content": f"{t['title']}\n{parent}"}))
    return out


def genetics_chunks():
    return medlineplus_chunks(GENETICS_FILE, "genetics")


def guide_chunks(path=GUIDES_FILE):
    parent_sp = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    child_sp = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        for i, parent in enumerate(parent_sp.split_text(g["text"])):
            for j, child in enumerate(child_sp.split_text(parent)):
                out.append(Document(page_content=f"{g['title']}\n{child}", metadata={
                    "id": f"guide-{g['id']}-{g['page']}-{i}-{j}", "doc_type": "guide", "title": g["title"],
                    "year": g["year"], "url": g["url"], "page_number": g["page"], "source": g["id"],
                    "parent_content": f"{g['title']}\n{parent}"}))
    return out


LOADERS = {"book": book_chunks, "medlineplus": medlineplus_chunks, "genetics": genetics_chunks, "guides": guide_chunks}


def load_corpus(sources):
    return [chunk for s in sources for chunk in LOADERS[s]()]
