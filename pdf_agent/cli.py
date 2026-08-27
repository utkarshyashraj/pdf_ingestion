"""
CLI for the PDF RAG agent.

    python -m pdf_agent.cli doctor
    python -m pdf_agent.cli ingest data/
    python -m pdf_agent.cli inspect data/26.6_UPDATE.pdf
    python -m pdf_agent.cli ask "What is bug 38751347?"
    python -m pdf_agent.cli chat
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from pdf_agent.agent import AgentState, RAGAgent
from pdf_agent.doctor import run_diagnostics
from pdf_ingestion.chunker import chunk_elements
from pdf_ingestion.config import ollama_config
from pdf_ingestion.parser import parse_document
from pdf_ingestion.push_to_vectordb import (
    DEFAULT_SOURCE,
    build_chunk_rows,
    document_keys,
    ingest_directory,
    ingest_pdf,
    merge_document_metadata,
    parse_timestamp,
)

logger = logging.getLogger(__name__)


def cmd_doctor(_args: argparse.Namespace) -> int:
    results = run_diagnostics()
    for result in results:
        print(result.render())

    failures = [result for result in results if not result.ok]
    print()
    if failures:
        print(f"{len(failures)} check(s) failed.")
        return 1

    print("All checks passed.")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    path = Path(args.path)

    if path.is_file() and path.suffix.lower() == ".pdf":
        payload = ingest_pdf(path, source_name=args.source)
    elif path.is_dir():
        payload = ingest_directory(path, source_name=args.source)
    else:
        print(f"Error: {path} is not a PDF file or a directory.", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2, default=str))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Parse and chunk without touching the database or the embedding host."""
    path = Path(args.path)
    parsed = parse_document(path)
    elements = parsed["elements"]
    document = parsed["document"]

    source_id, document_id = document_keys(path, args.source)
    chunks = chunk_elements(elements, doc_id=document_id, document=document)

    # Rendering the rows the ingest would write, rather than a separate preview,
    # keeps every column visible here as the schema grows. Only the embedding is
    # absent, since it needs the embedding host.
    doc_meta = merge_document_metadata(document)
    rows = build_chunk_rows(
        chunks,
        source_id=source_id,
        document_id=document_id,
        doc_meta=doc_meta,
        file_path=path,
        embedding_model=ollama_config.embedding_model,
        doc_timestamp=parse_timestamp(doc_meta.get("effective_date")),
    )

    for row in rows:
        row["metadata"] = json.loads(row["metadata"])

    print(
        json.dumps(
            {
                "file": path.name,
                "document_title": document["title"],
                "elements": len(elements),
                "chunks": len(chunks),
                "source_id": source_id,
                "document_id": document_id,
                "rows": rows[: args.limit],
            },
            indent=2,
            default=str,
        )
    )
    return 0


def _print_answer(state: AgentState) -> None:
    answer = state.answer_json
    print(f"\n{answer.get('answer', '(no answer)')}")
    print(f"  [confidence: {answer.get('confidence', 'unknown')}]")

    citations = answer.get("citations") or []
    if citations:
        print("  Citations:")
        for citation in citations:
            page = citation.get("page")
            suffix = f" p.{page}" if page else ""
            print(f"    - {citation.get('source', '?')}{suffix}")


def _run_turn(agent: RAGAgent, query: str) -> AgentState | None:
    state = agent.ask(query)

    if state.needs_clarification:
        question = state.ambiguity_analysis.get(
            "clarification_question", "Could you be more specific?"
        )
        print(f"\n{question}")
        try:
            reply = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        state = agent.ask(query, clarification_response=reply, state=state)

    return state


def cmd_ask(args: argparse.Namespace) -> int:
    agent = RAGAgent(top_k=args.top_k)
    state = _run_turn(agent, args.question)
    if state is None:
        return 1

    if args.json:
        print(json.dumps(state.answer_json, indent=2, default=str))
    else:
        _print_answer(state)
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    agent = RAGAgent(top_k=args.top_k)
    print("PDF RAG agent. Type 'quit' to exit.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            return 0

        if not query:
            continue
        if query.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            return 0

        state = _run_turn(agent, query)
        if state is not None:
            _print_answer(state)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest PDFs and query them.")
    parser.add_argument(
        "--verbose", action="store_true", help="Show pipeline logging"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check Ollama and database readiness")
    doctor.set_defaults(func=cmd_doctor)

    ingest = subparsers.add_parser("ingest", help="Ingest a PDF or a directory")
    ingest.add_argument("path")
    ingest.add_argument("--source", default=DEFAULT_SOURCE)
    ingest.set_defaults(func=cmd_ingest)

    inspect = subparsers.add_parser(
        "inspect", help="Show the rows an ingest would write, without writing them"
    )
    inspect.add_argument("path")
    inspect.add_argument("--limit", type=int, default=10)
    inspect.add_argument(
        "--source",
        default=DEFAULT_SOURCE,
        help="Source name, so the printed ids match the real ingest",
    )
    inspect.set_defaults(func=cmd_inspect)

    ask = subparsers.add_parser("ask", help="Ask a single question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--json", action="store_true", help="Emit the raw answer JSON")
    ask.set_defaults(func=cmd_ask)

    chat = subparsers.add_parser("chat", help="Interactive session")
    chat.add_argument("--top-k", type=int, default=5)
    chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
