"""End-to-end RAG: retrieve, apply the refusal threshold, synthesize an answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .embeddings import Embedder
from .index import Retrieved, VectorIndex
from .llm import DEFAULT_MODEL, REFUSAL, AnthropicClient, FakeClient, LLMClient

# Below this top-1 cosine similarity, the question is treated as out of scope
# and the pipeline refuses instead of inventing an answer.
DEFAULT_THRESHOLD = 0.25


@dataclass
class Answer:
    """Result of asking a question."""

    text: str
    retrieved: list[Retrieved]
    refused: bool
    top_score: float
    cited_indices: list[int] = field(default_factory=list)


class DocQuery:
    """A queryable RAG service over an indexed corpus."""

    def __init__(
        self,
        index: VectorIndex,
        client: LLMClient | None = None,
        top_k: int = 4,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.index = index
        self.client: LLMClient = client or FakeClient()
        self.top_k = top_k
        self.threshold = threshold

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        client: LLMClient | None = None,
        embedder: Embedder | None = None,
        top_k: int = 4,
        threshold: float = DEFAULT_THRESHOLD,
        max_chars: int = 600,
        overlap: int = 80,
    ) -> DocQuery:
        index = VectorIndex.from_directory(
            directory, embedder=embedder, max_chars=max_chars, overlap=overlap
        )
        return cls(index=index, client=client, top_k=top_k, threshold=threshold)

    def ask(self, question: str) -> Answer:
        retrieved = self.index.query(question, top_k=self.top_k)
        top_score = retrieved[0].score if retrieved else 0.0

        if not retrieved or top_score < self.threshold:
            return Answer(
                text=REFUSAL,
                retrieved=retrieved,
                refused=True,
                top_score=top_score,
                cited_indices=[],
            )

        text = self.client.answer(question, retrieved)
        refused = text.strip() == REFUSAL
        cited = _parse_citations(text, len(retrieved)) if not refused else []
        return Answer(
            text=text,
            retrieved=retrieved,
            refused=refused,
            top_score=top_score,
            cited_indices=cited,
        )


def _parse_citations(text: str, n: int) -> list[int]:
    """Extract distinct, in-range citation numbers ([1]-based) from an answer."""
    import re

    found = []
    for match in re.findall(r"\[(\d+)\]", text):
        idx = int(match)
        if 1 <= idx <= n and idx not in found:
            found.append(idx)
    return found


def build_client(use_anthropic: bool, model: str = DEFAULT_MODEL) -> LLMClient:
    """Construct the LLM client; falls back to FakeClient when asked."""
    if use_anthropic:
        return AnthropicClient(model=model)
    return FakeClient()
