"""docquery: an eval-first RAG service over your own documents."""

from .chunking import Chunk, chunk_text, load_chunks
from .embeddings import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    get_embedder,
)
from .index import Retrieved, VectorIndex
from .llm import (
    DEFAULT_MODEL,
    REFUSAL,
    AnthropicClient,
    FakeClient,
    LLMClient,
)
from .pipeline import Answer, DocQuery

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "chunk_text",
    "load_chunks",
    "Embedder",
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "get_embedder",
    "Retrieved",
    "VectorIndex",
    "AnthropicClient",
    "FakeClient",
    "LLMClient",
    "DEFAULT_MODEL",
    "REFUSAL",
    "Answer",
    "DocQuery",
    "__version__",
]
