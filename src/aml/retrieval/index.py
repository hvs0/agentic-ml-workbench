"""A small in-memory vector index with exact cosine search and save/load to disk."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.ingest import Chunk
from .embedder import Embedder


@dataclass(frozen=True)
class SearchHit:
    """One retrieval result."""

    doc_id: str
    text: str
    score: float


class VectorIndex:
    """Exact nearest-neighbour search. Fine up to tens of thousands of chunks."""

    def __init__(self, embedder: Embedder, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.embedder = embedder
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def build(cls, embedder: Embedder, chunks: list[Chunk]) -> "VectorIndex":
        vectors = embedder.embed([c.text for c in chunks])
        return cls(embedder, chunks, vectors)

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        """Return the top-k chunks by cosine similarity.

        Vectors are unit length, so the dot product equals cosine similarity.
        """
        if not self.chunks:
            return []
        query_vec = self.embedder.embed([query])[0]
        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:k]
        return [
            SearchHit(doc_id=self.chunks[i].doc_id, text=self.chunks[i].text, score=float(scores[i]))
            for i in top
        ]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = [{"doc_id": c.doc_id, "text": c.text} for c in self.chunks]
        np.savez(path, vectors=self.vectors, meta=np.array(json.dumps(meta)))

    @classmethod
    def load(cls, embedder: Embedder, path: Path) -> "VectorIndex":
        with np.load(path, allow_pickle=False) as data:
            vectors = data["vectors"]
            meta = json.loads(str(data["meta"]))
        chunks = [Chunk(doc_id=m["doc_id"], text=m["text"]) for m in meta]
        return cls(embedder, chunks, vectors)
