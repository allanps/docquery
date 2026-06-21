"""Document loading and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class Chunk:
    """A retrievable unit of text with provenance."""

    text: str
    source: str
    index: int  # position of the chunk within its source document


def _split_paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(
    text: str,
    source: str,
    max_chars: int = 600,
    overlap: int = 80,
) -> list[Chunk]:
    """Split text into overlapping chunks.

    Paragraphs are kept whole when they fit. Long paragraphs are sliced into
    windows of `max_chars` with `overlap` characters carried between windows so
    a sentence spanning a boundary is still retrievable.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    chunks: list[Chunk] = []
    index = 0
    for paragraph in _split_paragraphs(text):
        if len(paragraph) <= max_chars:
            chunks.append(Chunk(text=paragraph, source=source, index=index))
            index += 1
            continue
        start = 0
        step = max_chars - overlap
        while start < len(paragraph):
            window = paragraph[start : start + max_chars].strip()
            if window:
                chunks.append(Chunk(text=window, source=source, index=index))
                index += 1
            start += step
    return chunks


def read_pdf(path: Path) -> str:
    """Extract text from a PDF using pypdf."""
    from pypdf import PdfReader  # lazy import

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def read_document(path: Path) -> str:
    """Read a single document into text. Supports .md, .txt, .pdf."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8")
    raise ValueError(f"Unsupported file type: {suffix}")


def load_chunks(
    directory: Path,
    max_chars: int = 600,
    overlap: int = 80,
) -> list[Chunk]:
    """Load and chunk every supported document under a directory (recursively)."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    chunks: list[Chunk] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        text = read_document(path)
        source = str(path.relative_to(directory))
        chunks.extend(chunk_text(text, source=source, max_chars=max_chars, overlap=overlap))
    return chunks
