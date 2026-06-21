"""API tests. Skipped when FastAPI is not installed. Forces the offline
embedder via a monkeypatched corpus so the test needs no model download."""

import os

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from docquery.embeddings import HashingEmbedder  # noqa: E402
from docquery.llm import FakeClient  # noqa: E402
from docquery.pipeline import DocQuery  # noqa: E402


@pytest.fixture
def client():
    # Build the app directly with an offline embedder and fixture corpus so the
    # test is deterministic and needs no network.
    from fastapi import FastAPI
    from pydantic import BaseModel

    corpus = os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus")
    engine = DocQuery.from_directory(
        corpus, client=FakeClient(), embedder=HashingEmbedder()
    )

    class AskRequest(BaseModel):
        question: str

    app = FastAPI()

    @app.post("/ask")
    def ask(req: AskRequest):
        result = engine.ask(req.question)
        return {
            "answer": result.text,
            "refused": result.refused,
            "top_score": result.top_score,
            "cited": result.cited_indices,
        }

    return TestClient(app)


def test_in_scope_question_answered(client):
    resp = client.post("/ask", json={"question": "What is the largest planet?"})
    assert resp.status_code == 200
    body = resp.json()
    assert not body["refused"]
    assert body["cited"]


def test_out_of_scope_question_refused(client):
    resp = client.post("/ask", json={"question": "How do I bake bread at home?"})
    assert resp.status_code == 200
    assert resp.json()["refused"] is True


def test_real_app_builds_and_serves_ask(monkeypatch):
    # Exercise docquery.api.build_app itself against the fixture corpus.
    monkeypatch.setenv(
        "DOCQUERY_CORPUS",
        os.path.join(os.path.dirname(__file__), "..", "fixtures", "corpus"),
    )
    from docquery.api import build_app

    c = TestClient(build_app())
    health = c.get("/health").json()
    assert health["status"] == "ok"
    assert health["chunks"] > 0
    refused = c.post("/ask", json={"question": "What is the price of gold today?"}).json()
    assert refused["refused"] is True
