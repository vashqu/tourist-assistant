"""Embed attractions into a persistent Chroma collection and retrieve candidate ids for a query.

Retrieval only answers "which attractions are relevant?". Structured facts (hours, coordinates,
duration) are then looked up by id from the validated records in tourist.kb, never from the
vector store. See DECISIONS.md D6, D7, D8.
"""
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from tourist.models import Attraction

EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
CHROMA_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma"
COLLECTION = "attractions"


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def _collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # cosine distance; we supply our own embeddings, so Chroma's default embedder is never used
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def retrieval_text(a: Attraction) -> str:
    """The only text that is embedded (must stay well under the model's 128-token limit)."""
    return f"{a.name}. {a.area}. {', '.join(a.tags)}. {a.summary}"


def build_index(kb: dict[str, Attraction]) -> int:
    """(Re)build the index from scratch so it can never drift from the YAML records.
    Only attractions are embedded: notes are conditional guidance handled by code (kb.notes_for)."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    records = list(kb.values())
    _collection().add(
        ids=[a.id for a in records],
        embeddings=_model().encode([retrieval_text(a) for a in records]).tolist(),
        documents=[a.description for a in records],  # what the LLM will read
        metadatas=[
            {"source_id": a.source_id, "type": a.type, "setting": a.setting,
             "price_tier": a.price_tier, "child_friendly": a.child_friendly}
            for a in records
        ],
    )
    return len(records)


def retrieve(query: str, k: int = 3, where: dict | None = None) -> list[dict]:
    """Top-k attractions: [{"id", "source_id", "distance"}], closest first. `where` is a Chroma metadata
    filter, e.g. {"$and": [{"price_tier": "free"}, {"type": "viewpoint"}]}, built by code from the
    validated extraction, never by the LLM. The query is embedded here with our own model
    (never pass query_texts: Chroma would silently use its default embedder)."""
    res = _collection().query(
        query_embeddings=_model().encode([query]).tolist(), n_results=k, where=where
    )
    return [
        {"id": i, "source_id": m["source_id"], "distance": round(d, 3)}
        for i, m, d in zip(res["ids"][0], res["metadatas"][0], res["distances"][0])
    ]
