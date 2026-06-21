from pathlib import Path

import pytest

from docquery.chunking import Chunk, chunk_text, load_chunks


def test_short_paragraphs_stay_whole():
    text = "First paragraph.\n\nSecond paragraph."
    chunks = chunk_text(text, source="a.md")
    assert [c.text for c in chunks] == ["First paragraph.", "Second paragraph."]
    assert all(isinstance(c, Chunk) for c in chunks)
    assert [c.index for c in chunks] == [0, 1]


def test_long_paragraph_is_windowed_with_overlap():
    para = "word " * 300  # ~1500 chars, well over max_chars
    chunks = chunk_text(para, source="long.md", max_chars=200, overlap=50)
    assert len(chunks) > 1
    # Every window respects the size bound.
    assert all(len(c.text) <= 200 for c in chunks)
    # Consecutive windows overlap, so the end of one appears near the start of next.
    tail = chunks[0].text[-30:]
    assert tail.split()[-1] in chunks[1].text


def test_indices_are_sequential_per_document():
    para = "alpha " * 200
    chunks = chunk_text(para, source="x.md", max_chars=120, overlap=20)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_invalid_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("hi", source="a.md", max_chars=100, overlap=100)
    with pytest.raises(ValueError):
        chunk_text("hi", source="a.md", max_chars=0)


def test_load_chunks_reads_md_and_txt(tmp_path: Path):
    (tmp_path / "a.md").write_text("Alpha paragraph.", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Beta paragraph.", encoding="utf-8")
    (tmp_path / "ignore.log").write_text("noise", encoding="utf-8")
    chunks = load_chunks(tmp_path)
    sources = {c.source for c in chunks}
    assert sources == {"a.md", "b.txt"}
