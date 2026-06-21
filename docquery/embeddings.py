"""Text embedding backends.

The default backend is sentence-transformers `all-MiniLM-L6-v2`, which runs
fully offline on CPU once the model is cached. If the model cannot be loaded
(no local cache and no network), the code falls back to a deterministic
hashing embedder so that tests and the offline demo still run with no network
and no downloads. The fallback is not semantically meaningful; it exists only
to keep the pipeline reproducible without external dependencies.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_MINILM_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common English function words. Dropped by the fallback embedder so that
# questions sharing only stopwords ("what is the ...") don't get spurious
# similarity. This sharpens in-scope vs out-of-scope separation for the
# deterministic offline backend; the real MiniLM model handles this implicitly.
_STOPWORDS = frozenset(
    """a an the of to in on at for and or but is are was were be been being do does
    did how what which who whom whose when where why this that these those it its as
    by with from into about over under i you he she we they them my your his her our
    their me us can could should would will shall may might must not no nor so than
    too very just also then once here there all any some each more most other such own
    same up down out off again further""".split()
)


class Embedder(Protocol):
    """Maps a list of texts to an (n, dim) float32 matrix of unit vectors."""

    dim: int
    name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Deterministic offline embedder.

    Each token is hashed into a fixed set of dimensions with signed counts,
    producing a stable bag-of-words vector. Identical text always yields an
    identical vector, and texts that share tokens get non-zero cosine
    similarity. No network, no model files, no randomness.
    """

    name = "hashing-fallback"

    def __init__(self, dim: int = _MINILM_DIM) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[idx] += sign
        return vec

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        matrix = np.vstack([self._embed_one(t) for t in texts])
        return _normalize(matrix)


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers all-MiniLM-L6-v2 (real embeddings)."""

    name = "all-MiniLM-L6-v2"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # lazy import

        self._model = SentenceTransformer(model_name)
        # The accessor was renamed in sentence-transformers 5.x; support both.
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self.dim = int(get_dim())

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def get_embedder(prefer_real: bool = True) -> Embedder:
    """Return the best available embedder.

    Tries sentence-transformers first (real, offline-capable once cached).
    Falls back to the deterministic hashing embedder when the model cannot be
    loaded, so the pipeline always works with no network.
    """
    if prefer_real:
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            # No cached model and no network, or sentence-transformers missing.
            return HashingEmbedder()
    return HashingEmbedder()
