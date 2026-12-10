"""Embed MedlinePlus chunks locally and upsert them into the "medlineplus" namespace.

Deterministic IDs make this safe to re-run (it overwrites, never duplicates). The book's
vectors in the default namespace are not touched.  Run from the repo root:
    python scripts/index_medlineplus.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from langchain_pinecone import PineconeVectorStore  # noqa: E402

from src.corpus import NAMESPACES, medlineplus_chunks  # noqa: E402
from src.helper import download_embedding  # noqa: E402

load_dotenv()
chunks = medlineplus_chunks()
print(f"{len(chunks)} chunks to index", flush=True)
store = PineconeVectorStore.from_existing_index(index_name="medical-chatbot", embedding=download_embedding(),
                                                namespace=NAMESPACES["medlineplus"])
for i in range(0, len(chunks), 500):
    batch = chunks[i:i + 500]
    store.add_documents(batch, ids=[c.metadata["id"] for c in batch])
    print(f"  {i + len(batch)}/{len(chunks)}", flush=True)
print("done")
