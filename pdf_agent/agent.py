from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field

import requests

from pdf_agent.prompts import build_ambiguity_messages, build_synthesis_messages
from pdf_ingestion.config import (
    OllamaConfig,
    VectorDBConfig,
    ollama_config,
    vectordb_config,
)
from pdf_ingestion.embeddings import NomicEmbedder
from pdf_ingestion.identifiers import identifiers_in_query
from pdf_ingestion.retrieve import KnowledgeRetriever

logger = logging.getLogger(__name__)

# Metadata fields the agent is allowed to narrow on. Restricting this keeps a
# hallucinated dimension from silently filtering away every result.
FILTERABLE_DIMENSIONS = (
    "file_name",
    "version_label",
    "document_type",
    "geographic_scope",
    "scope",
    "language",
    "sensitivity",
)


@dataclass
class AgentState:
    query: str = ""
    clarified_filters: dict = field(default_factory=dict)
    retrieved_chunks: list[dict] = field(default_factory=list)
    ambiguity_analysis: dict = field(default_factory=dict)
    answer_json: dict = field(default_factory=dict)
    needs_clarification: bool = False


def _parse_json_from_llm(raw: str) -> dict:
    """Extract a JSON object from model output that may be fenced or prefixed."""
    cleaned = raw.strip()

    fenced = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _call_chat(
    messages: list[dict], config: OllamaConfig, temperature: float = 0.0
) -> str:
    endpoint = f"{config.base_url}/api/chat"
    payload = {
        "model": config.chat_model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
    }
    response = requests.post(endpoint, json=payload, timeout=180)
    response.raise_for_status()
    return response.json().get("message", {}).get("content", "")


class RAGAgent:
    """
    Retrieval agent with ambiguity detection, clarification, and synthesis.

    A query naming an exact identifier skips clarification, since hybrid
    retrieval can already pin the record and asking would only add a round
    trip.
    """

    def __init__(
        self,
        db_config: VectorDBConfig | None = None,
        llm_config: OllamaConfig | None = None,
        top_k: int = 5,
    ):
        self.db_config = db_config or vectordb_config
        self.llm_config = llm_config or ollama_config
        self.top_k = top_k
        self.embedder = NomicEmbedder(self.llm_config)
        self.retriever = KnowledgeRetriever(
            db_config=self.db_config, embedder=self.embedder
        )
        self._documents: list[dict] | None = None

    def available_documents(self) -> list[dict]:
        """Indexed documents, fetched once and reused across turns."""
        if self._documents is None:
            try:
                self._documents = self.retriever.list_documents()
            except Exception as exc:
                logger.warning("Could not list documents: %s", exc)
                self._documents = []
        return self._documents

    def ask(
        self,
        query: str,
        clarification_response: str | None = None,
        state: AgentState | None = None,
    ) -> AgentState:
        """
        Run one turn.

        Returns early with ``needs_clarification`` set when the query is
        ambiguous; call again with the user's reply and the same state.
        """
        if state is None:
            state = AgentState(query=query)
        else:
            state.query = query

        if clarification_response and state.needs_clarification:
            self._apply_clarification(state, clarification_response)
        else:
            self._retrieve(state)
            self._detect_ambiguity(state)
            if state.needs_clarification:
                return state

        self._synthesize(state)
        return state

    def _retrieve(self, state: AgentState) -> None:
        state.retrieved_chunks = self.retriever.retrieve(
            state.query,
            filters=state.clarified_filters or None,
            top_k=self.top_k,
        )

    def _detect_ambiguity(self, state: AgentState) -> None:
        if identifiers_in_query(state.query):
            logger.info("Query names an explicit identifier; skipping clarification")
            state.ambiguity_analysis = {
                "is_ambiguous": False,
                "reason": "query contains an explicit identifier",
            }
            state.needs_clarification = False
            return

        if not state.retrieved_chunks:
            state.ambiguity_analysis = {"is_ambiguous": False, "reason": "no matches"}
            state.needs_clarification = False
            return

        messages = build_ambiguity_messages(
            state.query,
            state.retrieved_chunks,
            available_documents=self.available_documents(),
        )
        try:
            analysis = _parse_json_from_llm(_call_chat(messages, self.llm_config))
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Ambiguity detection unavailable (%s); proceeding", exc)
            analysis = {"is_ambiguous": False}

        dimensions = [
            dimension
            for dimension in analysis.get("ambiguous_dimensions") or []
            if dimension in FILTERABLE_DIMENSIONS
        ]
        analysis["ambiguous_dimensions"] = dimensions

        # Without a filterable dimension or a question to ask, clarifying
        # cannot change the result.
        state.needs_clarification = bool(
            analysis.get("is_ambiguous")
            and dimensions
            and analysis.get("clarification_question")
        )
        state.ambiguity_analysis = analysis

        if state.needs_clarification:
            logger.info("Ambiguous on: %s", dimensions)

    def _resolve_document(self, reply: str) -> str | None:
        """
        Map a free-text answer onto an indexed file name.

        Users answer a "which document?" question in their own words, so an
        exact match is rare; the reply is scored against each known name by
        shared word stems.
        """
        documents = self.available_documents()
        if not documents:
            return None

        reply_words = {
            word for word in re.split(r"[^a-z0-9]+", reply.lower()) if len(word) > 2
        }
        if not reply_words:
            return None

        best_name, best_score = None, 0
        for document in documents:
            name = document.get("file_name")
            if not name:
                continue
            haystack = " ".join(
                filter(
                    None,
                    [name, document.get("topic_summary"), document.get("document_type")],
                )
            ).lower()
            name_words = {
                word for word in re.split(r"[^a-z0-9]+", haystack) if len(word) > 2
            }
            score = sum(
                1
                for reply_word in reply_words
                if any(
                    reply_word in name_word or name_word in reply_word
                    for name_word in name_words
                )
            )
            if score > best_score:
                best_name, best_score = name, score

        if best_name:
            logger.info("Resolved %r to document %s", reply, best_name)
        return best_name

    def _apply_clarification(self, state: AgentState, response: str) -> None:
        state.needs_clarification = False

        filters = {
            key: value
            for key, value in (
                state.ambiguity_analysis.get("proceed_with_filters") or {}
            ).items()
            if key in FILTERABLE_DIMENSIONS and value
        }

        reply = response.strip()
        for dimension in state.ambiguity_analysis.get("ambiguous_dimensions", []):
            if dimension == "file_name":
                resolved = self._resolve_document(reply)
                if resolved:
                    filters["file_name"] = resolved
                continue
            filters[dimension] = reply

        state.clarified_filters = filters
        logger.info("Re-retrieving with filters: %s", filters)

        self._retrieve(state)

        # A narrow filter can eliminate everything; an unfiltered answer beats
        # no answer at all.
        if not state.retrieved_chunks:
            logger.info("Filters matched nothing; retrying unfiltered")
            state.clarified_filters = {}
            self._retrieve(state)

    def _synthesize(self, state: AgentState) -> None:
        if not state.retrieved_chunks:
            state.answer_json = {
                "answer": "No indexed content matched this question.",
                "citations": [],
                "confidence": "low",
            }
            return

        messages = build_synthesis_messages(state.query, state.retrieved_chunks)
        raw = ""
        try:
            raw = _call_chat(messages, self.llm_config)
            answer = _parse_json_from_llm(raw)
        except (requests.RequestException, json.JSONDecodeError, ValueError) as exc:
            logger.warning("Synthesis JSON unavailable (%s)", exc)
            answer = {
                "answer": raw or f"Answer generation failed: {exc}",
                "citations": [],
                "confidence": "low",
            }

        answer.setdefault("citations", [])
        answer.setdefault("confidence", "low")
        state.answer_json = answer
