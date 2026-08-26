from __future__ import annotations

import logging
import time

import requests

from pdf_ingestion.config import OllamaConfig

logger = logging.getLogger(__name__)

# nomic-embed-text is trained with task prefixes and expects the indexing and
# query sides to be marked differently. Omitting them costs retrieval quality.
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

EXPECTED_DIMENSIONS = 768


class NomicEmbedder:
    """Wrapper around Ollama's nomic-embed-text."""

    def __init__(self, ollama_config: OllamaConfig | None = None, batch_size: int = 16):
        if ollama_config is None:
            from pdf_ingestion.config import ollama_config as _default

            ollama_config = _default
        self.config = ollama_config
        self.batch_size = batch_size
        self._endpoint = f"{self.config.base_url}/api/embed"

    def _call_ollama(
        self, texts: list[str], *, retries: int = 3, timeout: int = 120
    ) -> list[list[float]]:
        payload = {"model": self.config.embedding_model, "input": texts}

        for attempt in range(1, retries + 1):
            try:
                response = requests.post(self._endpoint, json=payload, timeout=timeout)
                response.raise_for_status()
                data = response.json()

                embeddings = data.get("embeddings") or data.get("embedding")
                if not embeddings:
                    raise ValueError(
                        f"Ollama returned no embeddings (keys: {sorted(data)})"
                    )
                if isinstance(embeddings[0], (int, float)):
                    embeddings = [embeddings]
                if len(embeddings) != len(texts):
                    raise ValueError(
                        f"Expected {len(texts)} embeddings, got {len(embeddings)}"
                    )
                return embeddings

            except (requests.RequestException, ValueError) as exc:
                logger.warning(
                    "Ollama embed attempt %d/%d failed: %s", attempt, retries, exc
                )
                if attempt == retries:
                    raise
                time.sleep(2**attempt)

        raise RuntimeError("unreachable")

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        prefixed = [prefix + text for text in texts]
        vectors: list[list[float]] = []

        for start in range(0, len(prefixed), self.batch_size):
            batch = prefixed[start : start + self.batch_size]
            vectors.extend(self._call_ollama(batch))

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed text for indexing. Applies the document task prefix."""
        if not texts:
            return []
        return self._embed(texts, DOCUMENT_PREFIX)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Applies the query task prefix."""
        return self._embed([text], QUERY_PREFIX)[0]

    def probe(self) -> int:
        """Embed a trivial string to confirm reachability and dimensionality."""
        vector = self.embed_query("ping")
        return len(vector)
