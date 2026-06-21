"""Eval harness: retrieval recall@k, citation accuracy, refusal accuracy.

Runs the full pipeline against a labeled fixture Q/A set using the deterministic
FakeClient and local embeddings, so the numbers are reproducible with no network
and no API key. Writes a metrics table to eval_report.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder
from .index import Retrieved
from .llm import LLMClient
from .pipeline import DocQuery

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
DEFAULT_CORPUS = FIXTURES / "corpus"
DEFAULT_QA = FIXTURES / "qa.json"


@dataclass
class EvalResult:
    """Aggregated metrics from one eval run."""

    top_k: int
    threshold: float
    embedder_name: str
    n_in_scope: int
    n_out_of_scope: int
    retrieval_recall_at_k: float
    citation_accuracy: float
    refusal_accuracy: float
    answer_keyword_accuracy: float

    def as_rows(self) -> list[tuple]:
        return [
            (
                "Retrieval recall@k",
                f"{self.retrieval_recall_at_k:.3f}",
                f"k={self.top_k}, in-scope questions",
            ),
            (
                "Citation accuracy",
                f"{self.citation_accuracy:.3f}",
                "cited chunks that support the claim",
            ),
            (
                "Answer keyword accuracy",
                f"{self.answer_keyword_accuracy:.3f}",
                "expected keyword present in answer",
            ),
            (
                "Refusal accuracy",
                f"{self.refusal_accuracy:.3f}",
                "out-of-scope questions refused",
            ),
        ]


def _citation_supported(
    cited_indices: list[int],
    retrieved: list[Retrieved],
    relevant_source: str,
) -> bool:
    """A citation is correct if every cited chunk comes from the relevant doc.

    The fixture labels which source document supports each in-scope question, so
    a faithful answer should cite only chunks drawn from that document.
    """
    if not cited_indices:
        return False
    for idx in cited_indices:
        chunk = retrieved[idx - 1].chunk  # citations are 1-based
        if chunk.source != relevant_source:
            return False
    return True


def run_eval(
    corpus_dir: Path = DEFAULT_CORPUS,
    qa_path: Path = DEFAULT_QA,
    client: LLMClient | None = None,
    embedder: Embedder | None = None,
    top_k: int = 4,
    threshold: float = 0.25,
) -> EvalResult:
    qa = json.loads(Path(qa_path).read_text(encoding="utf-8"))
    engine = DocQuery.from_directory(
        corpus_dir,
        client=client,
        embedder=embedder,
        top_k=top_k,
        threshold=threshold,
    )

    in_scope = qa["in_scope"]
    out_of_scope = qa["out_of_scope"]

    recall_hits = 0
    citation_hits = 0
    keyword_hits = 0
    for item in in_scope:
        result = engine.ask(item["question"])
        sources = {r.chunk.source for r in result.retrieved}
        if item["relevant_source"] in sources:
            recall_hits += 1
        if _citation_supported(result.cited_indices, result.retrieved, item["relevant_source"]):
            citation_hits += 1
        lowered = result.text.lower()
        if any(kw.lower() in lowered for kw in item["answer_keywords"]):
            keyword_hits += 1

    refusal_hits = 0
    for item in out_of_scope:
        result = engine.ask(item["question"])
        if result.refused:
            refusal_hits += 1

    n_in = len(in_scope)
    n_out = len(out_of_scope)
    return EvalResult(
        top_k=top_k,
        threshold=threshold,
        embedder_name=engine.index.embedder_name,
        n_in_scope=n_in,
        n_out_of_scope=n_out,
        retrieval_recall_at_k=recall_hits / n_in if n_in else 0.0,
        citation_accuracy=citation_hits / n_in if n_in else 0.0,
        refusal_accuracy=refusal_hits / n_out if n_out else 0.0,
        answer_keyword_accuracy=keyword_hits / n_in if n_in else 0.0,
    )


def render_report(result: EvalResult) -> str:
    lines = [
        "# docquery eval report",
        "",
        "Reproduce with `python -m docquery.eval` (offline, FakeClient + local embeddings).",
        "",
        f"- Embedder: `{result.embedder_name}`",
        f"- top_k: {result.top_k}",
        f"- Refusal threshold: {result.threshold}",
        f"- In-scope questions: {result.n_in_scope}",
        f"- Out-of-scope questions: {result.n_out_of_scope}",
        "",
        "| Metric | Score | Notes |",
        "| --- | --- | --- |",
    ]
    for name, score, note in result.as_rows():
        lines.append(f"| {name} | {score} | {note} |")
    lines.append("")
    return "\n".join(lines)


def write_report(result: EvalResult, path: Path) -> None:
    Path(path).write_text(render_report(result), encoding="utf-8")


def main() -> None:
    result = run_eval()
    report_path = Path(__file__).resolve().parent.parent / "eval_report.md"
    write_report(result, report_path)
    print(render_report(result))
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
