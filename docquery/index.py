"""In-memory cosine-similarity vector index over document chunks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunking import Chunk, load_chunks
from .embeddings import Embedder, get_embedder


@dataclass(frozen=True)
class Retrieved:
    """A chunk returned from a query with its similarity score."""

    chunk: Chunk
    score: float


class VectorIndex:
    """Stores chunk embeddings and answers nearest-neighbour queries by cosine.

    Vectors are stored unit-normalized, so a dot product is the cosine
    similarity. Retrieval is exact (brute force) -- adequate for the small,
    self-contained corpora this tool targets, and dependency-free (numpy only).
    """

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or get_embedder()
        self._chunks: list[Chunk] = []
        self._matrix: np.ndarray | None = None  # (n, dim), unit vectors

    @property
    def embedder_name(self) -> str:
        return self.embedder.name

    def __len__(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self.embedder.encode([c.text for c in chunks])
        self._chunks.extend(chunks)
        if self._matrix is None:
            self._matrix = vectors
        else:
            self._matrix = np.vstack([self._matrix, vectors])

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        embedder: Embedder | None = None,
        max_chars: int = 600,
        overlap: int = 80,
    ) -> VectorIndex:
        index = cls(embedder=embedder)
        index.add_chunks(load_chunks(directory, max_chars=max_chars, overlap=overlap))
        return index

    def query(self, question: str, top_k: int = 4) -> list[Retrieved]:
        """Return the top_k chunks most similar to the question, descending."""
        if self._matrix is None or len(self._chunks) == 0:
            return []
        if top_k <= 0:
            return []
        q = self.embedder.encode([question])[0]
        scores = self._matrix @ q  # cosine similarities (unit vectors)
        k = min(top_k, len(self._chunks))
        # argpartition for the top-k, then sort that slice by score descending.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [Retrieved(chunk=self._chunks[i], score=float(scores[i])) for i in top_idx]
