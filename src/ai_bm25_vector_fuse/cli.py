"""Command-line interface for indexing and searching."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .bm25 import BM25Index

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-bm25-vector-fuse",
        description="BM25 + dense vector hybrid search with Reciprocal Rank Fusion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  ai-bm25-vector-fuse index docs.jsonl --output index.npz\n"
            "  ai-bm25-vector-fuse search 'error handling' --index index.npz --top-k 10\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # index command
    index_parser = subparsers.add_parser("index", help="Build BM25 index from JSONL")
    index_parser.add_argument("input", type=Path, help="JSONL file with 'id' and 'text' fields")
    index_parser.add_argument("--output", type=Path, required=True, help="Output .npz index file")
    index_parser.add_argument("--k1", type=float, default=1.2, help="BM25 k1 parameter")
    index_parser.add_argument("--b", type=float, default=0.75, help="BM25 b parameter")

    # search command
    search_parser = subparsers.add_parser("search", help="Search BM25 index")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--index", type=Path, required=True, help="BM25 index file")
    search_parser.add_argument("--top-k", type=int, default=10, help="Number of results")
    search_parser.add_argument("--json", action="store_true", help="Output as JSON")

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _cmd_index(args: argparse.Namespace) -> int:
    documents: list[dict[str, Any]] = []
    with args.input.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            documents.append(json.loads(line))

    if not documents:
        print("error: no documents found", file=sys.stderr)
        return 1

    bm25 = BM25Index(params=type("Params", (), {"k1": args.k1, "b": args.b})())
    bm25.add_documents(documents)
    bm25.save(str(args.output))
    print(f"Indexed {len(documents)} documents to {args.output}", file=sys.stderr)
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    bm25 = BM25Index.load(str(args.index))
    results = bm25.search(args.query, top_k=args.top_k)

    if args.json:
        output = [{"id": doc_id, "score": score} for doc_id, score in results]
        json.dump(output, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
    else:
        for i, (doc_id, score) in enumerate(results, 1):
            print(f"{i}. {doc_id}\t{score:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "index":
            return _cmd_index(args)
        if args.command == "search":
            return _cmd_search(args)
        parser.print_help()
        return 1
    except Exception as error:  # pragma: no cover
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
