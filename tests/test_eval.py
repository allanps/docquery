"""The eval must run fully offline and produce real numbers."""

from docquery.embeddings import HashingEmbedder
from docquery.eval import render_report, run_eval


def _result():
    # Force the deterministic offline embedder so the suite needs no network.
    return run_eval(embedder=HashingEmbedder())


def test_eval_produces_metrics_in_unit_range():
    res = _result()
    for value in (
        res.retrieval_recall_at_k,
        res.citation_accuracy,
        res.refusal_accuracy,
        res.answer_keyword_accuracy,
    ):
        assert 0.0 <= value <= 1.0


def test_eval_counts_match_fixture():
    res = _result()
    assert res.n_in_scope == 8
    assert res.n_out_of_scope == 4


def test_eval_refuses_all_out_of_scope():
    # Out-of-scope questions share no vocabulary with the corpus, so the
    # threshold should refuse all of them with the offline embedder.
    res = _result()
    assert res.refusal_accuracy == 1.0


def test_eval_retrieval_recall_is_strong():
    res = _result()
    # Lexical-overlap retrieval should still find the right document most of the
    # time on this fixture; assert a conservative floor so the number is real.
    assert res.retrieval_recall_at_k >= 0.75


def test_report_renders_table():
    report = render_report(_result())
    assert "| Metric | Score | Notes |" in report
    assert "Retrieval recall@k" in report
    assert "Refusal accuracy" in report
