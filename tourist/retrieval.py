"""Embed attractions into a persistent Chroma collection and retrieve candidate ids for a query.

Retrieval only answers "which attractions are relevant?". Structured facts (hours, coordinates,
duration) are then looked up by id from the validated records in tourist.kb, never from the
vector store. See DECISIONS.md D6, D7, D8.
"""
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from tourist.models import Attraction, PracticalNote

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


def note_text(n: PracticalNote) -> str:
    return f"{n.title}. {', '.join(n.tags)}. {n.summary}"


def build_index(kb: dict[str, Attraction], notes: dict[str, PracticalNote] | None = None) -> int:
    """(Re)build the index from scratch so it can never drift from the YAML records."""
    notes = notes or {}
    if overlap := set(kb) & set(notes):
        raise ValueError(f"ids used by both an attraction and a note: {sorted(overlap)}")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    attractions, note_list = list(kb.values()), list(notes.values())
    _collection().add(
        ids=[a.id for a in attractions] + [n.id for n in note_list],
        embeddings=_model().encode(
            [retrieval_text(a) for a in attractions] + [note_text(n) for n in note_list]
        ).tolist(),
        documents=[a.description for a in attractions] + [n.description for n in note_list],  # what the LLM reads
        metadatas=[
            {"kind": "attraction", "source_id": a.source_id, "type": a.type, "setting": a.setting,
             "price_tier": a.price_tier, "child_friendly": a.child_friendly}
            for a in attractions
        ] + [{"kind": "note", "source_id": n.source_id, "category": n.category} for n in note_list],
    )
    return len(attractions) + len(note_list)


def retrieve(query: str, k: int = 3, where: dict | None = None) -> list[dict]:
    """Top-k documents for a query: [{"id", "kind", "source_id", "distance"}], closest first."""
    res = _collection().query(
        query_embeddings=_model().encode([query]).tolist(), n_results=k, where=where
    )
    return [
        {"id": i, "kind": m["kind"], "source_id": m["source_id"], "distance": round(d, 3)}
        for i, m, d in zip(res["ids"][0], res["metadatas"][0], res["distances"][0])
    ]
