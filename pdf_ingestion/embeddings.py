from __future__ import annotations

import logging
import time

import requests

from pdf_ingestion.config import GeminiConfig

logger = logging.getLogger(__name__)

# text-embedding-004 returns 768-d vectors by default, matching schema.sql.
EXPECTED_DIMENSIONS = 768


class GeminiEmbedder:
    """Embeddings via Google Gemini text-embedding-004."""

    def __init__(self, gemini_config: GeminiConfig | None = None, batch_size: int = 16):
        if gemini_config is None:
            from pdf_ingestion.config import gemini_config as _default

            gemini_config = _default
        self.config = gemini_config
        self.batch_size = batch_size
        if not self.config.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Copy .env.example to .env and set it."
            )
        model = self.config.embedding_model
        if not model.startswith("models/"):
            model = f"models/{model}"
        self._model = model
        self._endpoint = (
            f"{self.config.api_base.rstrip('/')}/{self._model}:batchEmbedContents"
        )

    def _call_gemini(
        self,
        texts: list[str],
        *,
        task_type: str,
        retries: int = 3,
        timeout: int = 120,
    ) -> list[list[float]]:
        payload = {
            "requests": [
                {
                    "model": self._model,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                }
                for text in texts
            ]
        }
        params = {"key": self.config.api_key}

        for attempt in range(1, retries + 1):
            try:
                response = requests.post(
                    self._endpoint,
                    params=params,
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )
                response.raise_for_status()
                data = response.json()
                raw_items = data.get("embeddings") or []
                embeddings: list[list[float]] = []
                for item in raw_items:
                    if isinstance(item, dict) and "values" in item:
                        embeddings.append(item["values"])
                    elif isinstance(item, dict) and "embedding" in item:
                        embeddings.append(item["embedding"]["values"])
                    else:
                        raise ValueError(f"Unexpected embedding item: {item}")
                if len(embeddings) != len(texts):
                    raise ValueError(
                        f"Expected {len(texts)} embeddings, got {len(embeddings)}"
                    )
                return embeddings

            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                logger.warning(
                    "Gemini embed attempt %d/%d failed: %s", attempt, retries, exc
                )
                if attempt == retries:
                    raise
                time.sleep(2**attempt)

        raise RuntimeError("unreachable")

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._call_gemini(batch, task_type=task_type))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed text for indexing."""
        if not texts:
            return []
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def probe(self) -> int:
        """Embed a trivial string to confirm reachability and dimensionality."""
        vector = self.embed_query("ping")
        return len(vector)


# Back-compat alias used by older call sites / notebooks.
NomicEmbedder = GeminiEmbedder
