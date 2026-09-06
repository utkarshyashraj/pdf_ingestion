"""
Live retrieval and agent behaviour tests.

Exercises the query shapes the corpus must handle: exact identifier lookup,
version-scoped questions across near-identical releases, cross-document
ambiguity between two different REST API guides, conceptual questions, and
questions the corpus cannot answer.

Requires Gemini API access and the PostgreSQL host to be reachable.

    python query_harness.py              # retrieval only, fast
    python query_harness.py --agent      # also drive the full agent loop
"""
from __future__ import annotations

import argparse
import logging
import sys

from pdf_agent.agent import RAGAgent
from pdf_ingestion.config import gemini_config, vectordb_config
from pdf_ingestion.embeddings import GeminiEmbedder
from pdf_ingestion.retrieve import KnowledgeRetriever

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

# Each case names the evidence that proves retrieval worked: a document that
# must appear, and/or a string that must occur in some retrieved chunk.
CASES = [
    {
        "shape": "identifier",
        "query": "What is bug 36201792?",
        "expect_text": "36201792",
    },
    {
        "shape": "identifier",
        "query": "Describe change request 38955753 and what it fixes.",
        "expect_text": "38955753",
    },
    {
        "shape": "version-scoped",
        "query": "What are the new features in the Siebel CRM 26.6 update?",
        "expect_doc": "26.6_UPDATE.pdf",
    },
    {
        "shape": "cross-document ambiguous",
        "query": "How do I authenticate against the REST API?",
        "expect_ambiguous": True,
    },
    {
        "shape": "cross-document ambiguous",
        "query": "What HTTP methods does the REST API support?",
        "expect_ambiguous": True,
    },
    {
        "shape": "document-scoped",
        "query": "In the Salesforce REST API guide, what is an sObject describe call?",
        "expect_doc": "SFDC_api_rest.pdf",
    },
    {
        "shape": "conceptual",
        "query": "What is the Siebel business process framework workflow used for?",
        "expect_doc": "business-process-framework-guide.pdf",
    },
    {
        "shape": "conceptual",
        "query": "What prospecting techniques are recommended for sales reps on LinkedIn?",
        "expect_doc": "AMP-Hubspot-Playbook-2024.pdf",
    },
    {
        "shape": "table lookup",
        "query": "What columns are defined on the S_ORG_EXT table?",
        "expect_doc": "data-model-reference-guide.pdf",
    },
    {
        "shape": "unanswerable",
        "query": "What is the melting point of tungsten carbide?",
        "expect_empty": True,
    },
]


def describe(chunks: list[dict], limit: int = 3) -> str:
    lines = []
    for chunk in chunks[:limit]:
        meta = chunk.get("metadata") or {}
        lines.append(
            f"      [{chunk.get('score', 0):.4f}] "
            f"{meta.get('file_name', '?')} p{meta.get('page_number', '?')} "
            f"| {(chunk.get('section') or '')[:52]}"
            f"\n            {chunk.get('content', '')[:110].strip()}"
        )
    return "\n".join(lines) or "      (nothing retrieved)"


def run_retrieval(retriever: KnowledgeRetriever) -> int:
    failures = 0

    for case in CASES:
        chunks = retriever.retrieve(case["query"], top_k=8)
        docs = {
            (chunk.get("metadata") or {}).get("file_name") for chunk in chunks
        }
        blob = " ".join(chunk.get("content", "") for chunk in chunks)

        problems = []
        if case.get("expect_text") and case["expect_text"] not in blob:
            problems.append(f"missing {case['expect_text']!r} in results")
        if case.get("expect_doc") and case["expect_doc"] not in docs:
            problems.append(
                f"expected {case['expect_doc']}, got {sorted(d for d in docs if d)}"
            )
        if case.get("expect_ambiguous") and len(docs - {None}) < 2:
            problems.append(f"expected several documents, got {sorted(docs)}")

        status = "FAIL" if problems else "ok"
        if problems:
            failures += 1

        print(f"  [{status:4}] {case['shape']:24} {case['query'][:58]}")
        for problem in problems:
            print(f"         -> {problem}")
        print(describe(chunks))

    return failures


def run_agent(agent: RAGAgent) -> int:
    failures = 0

    documents = agent.available_documents()
    print(f"\n  Indexed documents: {[d['file_name'] for d in documents]}\n")

    for case in CASES:
        state = agent.ask(case["query"])

        problems = []
        if case.get("expect_ambiguous") and not state.needs_clarification:
            problems.append("expected a clarification question, answered directly")

        status = "FAIL" if problems else "ok"
        if problems:
            failures += 1

        print(f"  [{status:4}] {case['shape']:24} {case['query'][:58]}")
        for problem in problems:
            print(f"         -> {problem}")

        if state.needs_clarification:
            question = (state.ambiguity_analysis or {}).get("clarification_question")
            print(f"         asks: {question}")
            # Answer the clarification the way a user would, and confirm the
            # follow-up narrows the evidence to a single document.
            state = agent.ask(
                case["query"], clarification_response="the Siebel one", state=state
            )
            docs = {
                (c.get("metadata") or {}).get("file_name")
                for c in state.retrieved_chunks
            }
            print(f"         narrowed to: {sorted(d for d in docs if d)}")

        answer = (state.answer_json or {}).get("answer") or ""
        print(f"         answer: {answer[:200].strip()}")

    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", action="store_true", help="Drive the agent loop too")
    args = parser.parse_args()

    embedder = GeminiEmbedder(gemini_config)
    retriever = KnowledgeRetriever(db_config=vectordb_config, embedder=embedder)

    print("Retrieval:")
    failures = run_retrieval(retriever)

    if args.agent:
        print("\nAgent:")
        failures += run_agent(RAGAgent())

    print(f"\n{len(CASES)} cases, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
