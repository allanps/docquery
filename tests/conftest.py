"""Shared test fixtures. Forces the deterministic offline embedder so the suite
runs with no network and no model download, and is fully reproducible."""

import pytest

from docquery.embeddings import HashingEmbedder
from docquery.index import VectorIndex
from docquery.llm import FakeClient
from docquery.pipeline import DocQuery


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def sample_chunks():
    from docquery.chunking import Chunk

    return [
        Chunk(
            text="Jupiter is the largest planet in the Solar System.",
            source="space.md",
            index=0,
        ),
        Chunk(text="Mercury is the closest planet to the Sun.", source="space.md", index=1),
        Chunk(
            text="Chlorophyll is the green pigment that absorbs light.",
            source="bio.md",
            index=2,
        ),
    ]


@pytest.fixture
def index(embedder, sample_chunks):
    idx = VectorIndex(embedder=embedder)
    idx.add_chunks(sample_chunks)
    return idx


@pytest.fixture
def engine(index):
    return DocQuery(index=index, client=FakeClient(), top_k=3, threshold=0.25)
