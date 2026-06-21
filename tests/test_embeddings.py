import numpy as np

from docquery.embeddings import HashingEmbedder, get_embedder


def test_hashing_embedder_is_deterministic():
    emb = HashingEmbedder()
    a = emb.encode(["the quick brown fox"])
    b = emb.encode(["the quick brown fox"])
    assert np.allclose(a, b)


def test_vectors_are_unit_normalized():
    emb = HashingEmbedder()
    vecs = emb.encode(["alpha beta gamma", "delta epsilon"])
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_shared_tokens_give_higher_similarity():
    emb = HashingEmbedder()
    vecs = emb.encode(
        [
            "jupiter is the largest planet",
            "jupiter is a giant planet",
            "chlorophyll absorbs sunlight",
        ]
    )
    sim_related = float(vecs[0] @ vecs[1])
    sim_unrelated = float(vecs[0] @ vecs[2])
    assert sim_related > sim_unrelated


def test_empty_input_returns_empty_matrix():
    emb = HashingEmbedder()
    out = emb.encode([])
    assert out.shape == (0, emb.dim)


def test_get_embedder_falls_back_when_real_unavailable():
    # prefer_real=False must always return the offline embedder.
    emb = get_embedder(prefer_real=False)
    assert isinstance(emb, HashingEmbedder)
