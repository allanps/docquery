"""Optional FastAPI app exposing /ask.

Run with: uvicorn docquery.api:app
Configure the corpus with the DOCQUERY_CORPUS env var (default fixtures/corpus).
Set DOCQUERY_ANTHROPIC=1 to synthesize answers with Claude instead of the
deterministic FakeClient.

FastAPI and pydantic are imported lazily inside build_app, so importing this
module (and the rest of the package) never requires them to be installed.

Note: this module deliberately does NOT use `from __future__ import
annotations`. FastAPI resolves route parameter types from real annotation
objects; string annotations to closure-local Pydantic models would not resolve
and the request body would be misread as query params.
"""

import os
from pathlib import Path


def build_app():
    from fastapi import FastAPI
    from pydantic import BaseModel

    from .pipeline import DocQuery, build_client

    corpus = Path(os.environ.get("DOCQUERY_CORPUS", "fixtures/corpus"))
    use_anthropic = os.environ.get("DOCQUERY_ANTHROPIC") == "1"
    client = build_client(use_anthropic)
    engine = DocQuery.from_directory(corpus, client=client)

    class AskRequest(BaseModel):
        question: str

    class Source(BaseModel):
        index: int
        source: str
        score: float
        cited: bool

    class AskResponse(BaseModel):
        answer: str
        refused: bool
        top_score: float
        sources: list[Source]

    app = FastAPI(title="docquery", version="0.1.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "chunks": len(engine.index),
            "embedder": engine.index.embedder_name,
        }

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        result = engine.ask(req.question)
        sources = [
            Source(
                index=i,
                source=item.chunk.source,
                score=item.score,
                cited=i in result.cited_indices,
            )
            for i, item in enumerate(result.retrieved, start=1)
        ]
        return AskResponse(
            answer=result.text,
            refused=result.refused,
            top_score=result.top_score,
            sources=sources,
        )

    return app


# Module-level app for `uvicorn docquery.api:app`. Guarded so import never fails
# when FastAPI is absent; the error surfaces only when the app is actually used.
try:
    app = build_app()
except ImportError:  # pragma: no cover - only when FastAPI is not installed
    app = None
