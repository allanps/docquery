from docquery.chunking import Chunk
from docquery.index import Retrieved
from docquery.llm import REFUSAL, FakeClient, format_context


def _retrieved():
    return [
        Retrieved(
            chunk=Chunk(
                text="Jupiter is the largest planet. It is a gas giant.",
                source="space.md",
                index=0,
            ),
            score=0.9,
        ),
        Retrieved(
            chunk=Chunk(text="Mercury is the smallest planet.", source="space.md", index=1),
            score=0.5,
        ),
    ]


def test_fake_client_is_deterministic():
    client = FakeClient()
    r = _retrieved()
    assert client.answer("q", r) == client.answer("q", r)


def test_fake_client_emits_inline_citations():
    client = FakeClient(max_chunks=2)
    out = client.answer("q", _retrieved())
    assert "[1]" in out
    assert "[2]" in out


def test_fake_client_refuses_without_context():
    assert FakeClient().answer("q", []) == REFUSAL


def test_format_context_numbers_chunks():
    out = format_context(_retrieved())
    assert "[1]" in out and "[2]" in out
    assert "space.md" in out


def test_anthropic_import_is_lazy():
    # Importing the module must not require the anthropic package or a key.
    import importlib

    mod = importlib.import_module("docquery.llm")
    assert hasattr(mod, "AnthropicClient")
