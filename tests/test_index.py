from docquery.chunking import Chunk
from docquery.index import VectorIndex


def test_retrieval_orders_by_descending_similarity(index):
    results = index.query("Which planet is the biggest?", top_k=3)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieval_returns_most_relevant_first(index):
    results = index.query("largest planet Jupiter", top_k=3)
    assert "Jupiter" in results[0].chunk.text


def test_top_k_limits_results(index):
    results = index.query("planet", top_k=1)
    assert len(results) == 1


def test_empty_index_returns_nothing(embedder):
    idx = VectorIndex(embedder=embedder)
    assert idx.query("anything", top_k=3) == []


def test_top_k_clamped_to_corpus_size(index):
    results = index.query("planet", top_k=99)
    assert len(results) == len(index)


def test_add_chunks_extends_existing_matrix(embedder):
    idx = VectorIndex(embedder=embedder)
    idx.add_chunks([Chunk(text="first chunk text", source="a.md", index=0)])
    idx.add_chunks([Chunk(text="second chunk text", source="a.md", index=1)])
    assert len(idx) == 2
    assert len(idx.query("chunk", top_k=5)) == 2
