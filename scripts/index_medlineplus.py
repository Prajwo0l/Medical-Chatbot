"""Embed MedlinePlus or guideline chunks locally and upsert them into their own Pinecone namespace.

Deterministic IDs make this safe to re-run (it overwrites, never duplicates). The book's
vectors in the default namespace are not touched.  Run from the repo root:
    python scripts/index_medlineplus.py              # health topics
    python scripts/index_medlineplus.py genetics     # genetic conditions
    python scripts/index_medlineplus.py guides       # government guidelines
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402
from langchain_pinecone import PineconeVectorStore  # noqa: E402

from src.corpus import LOADERS, NAMESPACES  # noqa: E402
from src.helper import download_embedding  # noqa: E402

load_dotenv()
source = sys.argv[1] if len(sys.argv) > 1 else "medlineplus"
if source not in ("medlineplus", "genetics", "guides"):
    sys.exit("usage: python scripts/index_medlineplus.py [medlineplus|genetics|guides]")
chunks = LOADERS[source]()
print(f"{len(chunks)} chunks to index", flush=True)
store = PineconeVectorStore.from_existing_index(index_name="medical-chatbot", embedding=download_embedding(),
                                                namespace=NAMESPACES[source])
for i in range(0, len(chunks), 500):
    batch = chunks[i:i + 500]
    store.add_documents(batch, ids=[c.metadata["id"] for c in batch])
    print(f"  {i + len(batch)}/{len(chunks)}", flush=True)
print("done")
