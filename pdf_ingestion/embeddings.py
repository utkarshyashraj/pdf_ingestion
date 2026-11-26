"""
Embeddings through the Gemini API's batchEmbedContents endpoint.

The request contract follows Google's documentation (ai.google.dev, checked
2026-10): each request in ``requests[]`` is an EmbedContentRequest whose
``embedContentConfig`` carries ``outputDimensionality``; the response's
``embeddings[]`` are ContentEmbedding objects with ``values``. Behaviour that
differs by model is kept in MODEL_CONTRACTS and applied only where documented.
"""
from __future__ import annotations

import logging
import math
import time

import requests

from pdf_ingestion.config import ConfigurationError, GeminiConfig

logger = logging.getLogger(__name__)

# Requested from the model and matching vector(768) in schema.sql. Both Gemini
# embedding models default to 3072; 768 is one of their recommended sizes.
EXPECTED_DIMENSIONS = 768

# Per-model request rules, as documented:
#   gemini-embedding-2 rejects task_type; the retrieval role is written into
#   the text as a prefix, and truncated sizes such as 768 come back normalised.
#   gemini-embedding-001 takes the task type in EmbedContentConfig, and sizes
#   other than 3072 must be normalised by the caller.
# Documents carry their title inside the text already, so the title is "none".
MODEL_CONTRACTS = {
    "gemini-embedding-2": {
        "prefixes": {
            "RETRIEVAL_QUERY": "task: search result | query: {text}",
            "RETRIEVAL_DOCUMENT": "title: none | text: {text}",
        },
        "normalise": False,
    },
    "gemini-embedding-001": {"prefixes": None, "normalise": True},
}

# Failures worth paying to retry; anything else is deterministic.
TRANSIENT_STATUS = {429, 500, 502, 503, 504}


class EmbeddingResponseError(RuntimeError):
    """The API answered, but not with what was asked for; retrying cannot help."""


class EmbeddingDimensionError(EmbeddingResponseError):
    """Vectors of the wrong size: a model/configuration mismatch, not a transient fault."""


def _normalised(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _api_error(response: requests.Response) -> str:
    """The API's own error message, without the request URL."""
    try:
        detail = response.json().get("error", {}).get("message", "")
    except ValueError:
        detail = ""
    return f"HTTP {response.status_code}" + (f": {detail}" if detail else "")


class GeminiEmbedder:
    """Document and query embeddings in one vector space, from one configured model."""

    def __init__(self, gemini_config: GeminiConfig | None = None, batch_size: int = 16):
        if gemini_config is None:
            from pdf_ingestion.config import gemini_config as _default

            gemini_config = _default
        self.config = gemini_config
        self.batch_size = batch_size
        self.config.require_embedding()

        name = self.config.embedding_model.removeprefix("models/")
        if name not in MODEL_CONTRACTS:
            raise ConfigurationError(
                f"EMBEDDING_MODEL {name!r} has no documented request contract here; "
                f"supported: {', '.join(MODEL_CONTRACTS)}"
            )
        self._contract = MODEL_CONTRACTS[name]
        self._model = f"models/{name}"
        self._endpoint = f"{self.config.api_base.rstrip('/')}/{self._model}:batchEmbedContents"

    def request_for(self, text: str, task_type: str) -> dict:
        """The EmbedContentRequest sent for one text; ingestion and queries share it."""
        config: dict = {"outputDimensionality": EXPECTED_DIMENSIONS}
        prefixes = self._contract["prefixes"]
        if prefixes:
            text = prefixes[task_type].format(text=text)
        else:
            config["taskType"] = task_type
        return {
            "model": self._model,
            "content": {"parts": [{"text": text}]},
            "embedContentConfig": config,
        }

    def _post(self, batch: list[dict], *, retries: int = 3, timeout: int = 120) -> list[list[float]]:
        # The key travels in a header, never in the URL, so it cannot surface
        # in exception text or logs.
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.config.api_key}
        for attempt in range(1, retries + 1):
            try:
                response = requests.post(
                    self._endpoint, headers=headers, json={"requests": batch}, timeout=timeout
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                failure = f"{exc.__class__.__name__}"
            else:
                if response.ok:
                    return self._vectors(response, expected=len(batch))
                if response.status_code not in TRANSIENT_STATUS:
                    raise EmbeddingResponseError(
                        f"Gemini batchEmbedContents rejected the request ({_api_error(response)})"
                    )
                failure = _api_error(response)

            logger.warning("Gemini embed attempt %d/%d failed: %s", attempt, retries, failure)
            if attempt == retries:
                raise EmbeddingResponseError(f"Gemini batchEmbedContents unavailable ({failure})")
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    def _vectors(self, response: requests.Response, *, expected: int) -> list[list[float]]:
        try:
            items = response.json().get("embeddings")
            vectors = [item["values"] for item in items]
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise EmbeddingResponseError(
                f"Unexpected batchEmbedContents response: no embeddings[].values ({exc.__class__.__name__})"
            ) from exc
        if len(vectors) != expected:
            raise EmbeddingResponseError(f"Expected {expected} embeddings, got {len(vectors)}")
        sizes = sorted({len(vector) for vector in vectors})
        if sizes != [EXPECTED_DIMENSIONS]:
            raise EmbeddingDimensionError(
                f"{self.config.embedding_model} returned {sizes}-dimensional vectors; "
                f"the schema stores {EXPECTED_DIMENSIONS}"
            )
        if self._contract["normalise"]:
            vectors = [_normalised(vector) for vector in vectors]
        return vectors

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._post([self.request_for(text, task_type) for text in batch]))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed text for indexing."""
        if not texts:
            return []
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def probe(self) -> dict[str, int]:
        """
        One API call embedding a document-form and a query-form text, exactly as
        ingestion and search build them. Returns each vector's dimension; not
        retried, so it costs a single request.
        """
        batch = [self.request_for("ping", "RETRIEVAL_DOCUMENT"), self.request_for("ping", "RETRIEVAL_QUERY")]
        document, query = self._post(batch, retries=1)
        return {"document": len(document), "query": len(query)}


# Back-compat alias used by older call sites / notebooks.
NomicEmbedder = GeminiEmbedder
