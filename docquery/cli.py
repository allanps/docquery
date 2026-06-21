"""Command-line interface for docquery.

Subcommands:
  docquery ingest <dir>      Index a directory and report how many chunks.
  docquery ask "<question>"  Ask a question against an indexed directory.
  docquery eval              Run the offline eval and write eval_report.md.

By default everything runs offline with the deterministic FakeClient and local
embeddings. Pass --anthropic to synthesize answers with Claude (requires the
anthropic package and ANTHROPIC_API_KEY).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .eval import main as eval_main
from .llm import DEFAULT_MODEL
from .pipeline import DEFAULT_THRESHOLD, DocQuery, build_client


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--top-k", type=int, default=4, help="chunks to retrieve")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="minimum top-1 cosine similarity before refusing",
    )
    parser.add_argument(
        "--anthropic",
        action="store_true",
        help="use the real Anthropic client for answer synthesis",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Claude model id")


def cmd_ingest(args: argparse.Namespace) -> int:
    engine = DocQuery.from_directory(
        Path(args.directory), top_k=args.top_k, threshold=args.threshold
    )
    print(f"Indexed {len(engine.index)} chunks from {args.directory}")
    print(f"Embedder: {engine.index.embedder_name}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    client = build_client(args.anthropic, model=args.model)
    engine = DocQuery.from_directory(
        Path(args.directory),
        client=client,
        top_k=args.top_k,
        threshold=args.threshold,
    )
    result = engine.ask(args.question)
    print(result.text)
    print()
    if result.refused:
        print(f"(refused; top similarity {result.top_score:.3f} < {args.threshold})")
        return 0
    print(f"(top similarity {result.top_score:.3f})")
    print("Sources:")
    for i, item in enumerate(result.retrieved, start=1):
        marker = "*" if i in result.cited_indices else " "
        print(f"  [{i}]{marker} {item.chunk.source}  (score {item.score:.3f})")
    return 0


def cmd_eval(_args: argparse.Namespace) -> int:
    eval_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docquery", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="index a directory of documents")
    p_ingest.add_argument("directory", help="directory of .md/.txt/.pdf files")
    _add_common(p_ingest)
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="ask a question against a directory")
    p_ask.add_argument("question", help="the question to answer")
    p_ask.add_argument(
        "--directory",
        "-d",
        default="fixtures/corpus",
        help="directory of documents to query (default: fixtures/corpus)",
    )
    _add_common(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="run the offline eval and write a report")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
