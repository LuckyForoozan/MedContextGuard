"""Embed PubMed abstracts into a persistent ChromaDB collection (data/vectordb/)."""
import json
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parent.parent
ABSTRACTS = ROOT / "data" / "pubmed" / "abstracts.json"
DB_DIR = ROOT / "data" / "vectordb"
COLLECTION = "pubmed_guidelines"
MODEL = "all-MiniLM-L6-v2"


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL)
    return client.get_or_create_collection(COLLECTION, embedding_function=embed_fn)


def build():
    articles = json.loads(ABSTRACTS.read_text(encoding="utf-8"))
    col = get_collection()

    ids, docs, metas = [], [], []
    seen = set()
    for a in articles:
        uid = f'{a["pmid"]}_{a["topic"]}'
        if uid in seen:
            continue
        seen.add(uid)
        try:
            year = int(a["year"])
        except (TypeError, ValueError):
            year = 0
        ids.append(uid)
        docs.append(f'{a["title"]}. {a["abstract"]}')
        metas.append({"pmid": a["pmid"], "topic": a["topic"], "title": a["title"],
                      "year": year, "source": "pubmed"})

    col.upsert(ids=ids, documents=docs, metadatas=metas)
    print(f"Stored {col.count()} abstracts in {DB_DIR}")


def search(query: str, n: int = 5):
    """Return the top-n most similar abstracts for a query (used later by the pipeline)."""
    col = get_collection()
    res = col.query(query_texts=[query], n_results=n)
    return [
        {"text": d, "metadata": m, "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


if __name__ == "__main__":
    build()
    for hit in search("blood pressure target for hypertension", 3):
        m = hit["metadata"]
        print(f'- [{m["year"]}] {m["title"][:90]} (PMID {m["pmid"]})')