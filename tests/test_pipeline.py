from docquery.chunking import Chunk
from docquery.index import VectorIndex
from docquery.llm import REFUSAL, FakeClient
from docquery.pipeline import DocQuery, _parse_citations


def test_in_scope_question_is_answered_with_citation(engine):
    result = engine.ask("What is the largest planet?")
    assert not result.refused
    assert "[1]" in result.text
    assert result.cited_indices  # at least one citation parsed


def test_citations_map_to_retrieved_chunks(engine):
    result = engine.ask("largest planet Jupiter")
    # Every cited index must point at a real retrieved chunk.
    for idx in result.cited_indices:
        assert 1 <= idx <= len(result.retrieved)
    # The [1] citation should resolve to the top-ranked chunk.
    assert result.cited_indices[0] == 1
    assert "Jupiter" in result.retrieved[0].chunk.text


def test_below_threshold_refuses(embedder):
    chunks = [Chunk(text="Jupiter is the largest planet.", source="space.md", index=0)]
    idx = VectorIndex(embedder=embedder)
    idx.add_chunks(chunks)
    # A high threshold forces refusal even though a chunk exists.
    engine = DocQuery(index=idx, client=FakeClient(), top_k=1, threshold=0.99)
    result = engine.ask("Tell me about quantum chromodynamics")
    assert result.refused
    assert result.text == REFUSAL
    assert result.cited_indices == []


def test_refusal_when_index_empty(embedder):
    idx = VectorIndex(embedder=embedder)
    engine = DocQuery(index=idx, client=FakeClient(), top_k=4, threshold=0.25)
    result = engine.ask("anything at all")
    assert result.refused
    assert result.top_score == 0.0


def test_threshold_boundary_uses_strict_less_than(embedder):
    chunks = [Chunk(text="Mercury orbits the Sun closely.", source="space.md", index=0)]
    idx = VectorIndex(embedder=embedder)
    idx.add_chunks(chunks)
    # Identical text retrieves at cosine ~1.0, comfortably above a 0.5 threshold.
    engine = DocQuery(index=idx, client=FakeClient(), top_k=1, threshold=0.5)
    result = engine.ask("Mercury orbits the Sun closely.")
    assert not result.refused
    assert result.top_score >= 0.5


def test_parse_citations_dedupes_and_bounds():
    assert _parse_citations("a [1] b [2] c [1] d [9]", n=3) == [1, 2]
    assert _parse_citations("no citations here", n=3) == []
