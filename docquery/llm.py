"""LLM client interface plus a real Anthropic adapter and a deterministic fake.

The interface is a single method: given a question and the retrieved context
chunks (already numbered for citation), produce a grounded answer string whose
claims cite the supporting chunks as [1], [2], and so on.

`AnthropicClient` is the real default (claude-sonnet-4-6 for cost). The
Anthropic SDK import is lazy, so importing this module never requires the SDK
or an API key. `FakeClient` is deterministic and extractive; it powers the
tests and the offline demo/eval so the whole pipeline is reproducible with no
network and no key.
"""

from __future__ import annotations

from typing import Protocol

from .index import Retrieved

# Latest Claude model ids. Default to sonnet for cost.
MODEL_OPUS = "claude-opus-4-8"
MODEL_SONNET = "claude-sonnet-4-6"
MODEL_HAIKU = "claude-haiku-4-5-20251001"
DEFAULT_MODEL = MODEL_SONNET

REFUSAL = "I don't have enough context to answer that."

SYSTEM_PROMPT = (
    "You answer questions strictly from the provided numbered context. "
    "Cite every claim with the bracketed number of the supporting context "
    "chunk, like [1] or [2][3]. Use only the context; do not add outside "
    "facts. If the context does not contain the answer, reply exactly: "
    f"\"{REFUSAL}\""
)


def format_context(retrieved: list[Retrieved]) -> str:
    """Render retrieved chunks as a numbered context block for the prompt."""
    lines = []
    for i, item in enumerate(retrieved, start=1):
        lines.append(f"[{i}] (source: {item.chunk.source}) {item.chunk.text}")
    return "\n\n".join(lines)


class LLMClient(Protocol):
    """Synthesizes a grounded, cited answer from retrieved context."""

    def answer(self, question: str, retrieved: list[Retrieved]) -> str:
        ...


class FakeClient:
    """Deterministic, extractive client for tests and offline use.

    Stitches the top retrieved chunks into a short answer and appends inline
    citations to the chunks it used. No network, no key, no randomness. Given
    the same retrieval, it always returns the same string.
    """

    def __init__(self, max_chunks: int = 2, sentences_per_chunk: int = 1) -> None:
        self.max_chunks = max_chunks
        self.sentences_per_chunk = sentences_per_chunk

    @staticmethod
    def _first_sentences(text: str, n: int) -> str:
        import re

        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return " ".join(sentences[:n]).strip()

    def answer(self, question: str, retrieved: list[Retrieved]) -> str:
        if not retrieved:
            return REFUSAL
        used = retrieved[: self.max_chunks]
        parts = []
        for i, item in enumerate(used, start=1):
            snippet = self._first_sentences(item.chunk.text, self.sentences_per_chunk)
            if snippet:
                parts.append(f"{snippet} [{i}]")
        if not parts:
            return REFUSAL
        return " ".join(parts)


class AnthropicClient:
    """Real client backed by the Anthropic Messages API.

    The SDK is imported lazily inside __init__ so importing this module does
    not require `anthropic` to be installed or an API key to be set.
    """

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 1024) -> None:
        import anthropic  # lazy import

        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic()

    def answer(self, question: str, retrieved: list[Retrieved]) -> str:
        if not retrieved:
            return REFUSAL
        context = format_context(retrieved)
        user = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer using only the context above, with inline [n] citations."
        )
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        ).strip()
