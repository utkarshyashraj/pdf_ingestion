from __future__ import annotations

import logging
import time

import requests

from pdf_ingestion.config import GeminiConfig

logger = logging.getLogger(__name__)


def messages_to_gemini(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """Convert OpenAI-style chat messages into Gemini contents + system text."""
    system_parts: list[str] = []
    contents: list[dict] = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "system":
            system_parts.append(content)
        elif role == "assistant":
            contents.append({"role": "model", "parts": [{"text": content}]})
        else:
            contents.append({"role": "user", "parts": [{"text": content}]})
    system = "\n\n".join(system_parts) if system_parts else None
    return system, contents


def call_gemini_chat(
    messages: list[dict],
    config: GeminiConfig,
    *,
    temperature: float = 0.0,
    json_mode: bool = True,
    retries: int = 3,
    timeout: int = 180,
) -> str:
    """Call Gemini generateContent and return the text response."""
    if not config.api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and set it."
        )

    model = config.chat_model
    if not model.startswith("models/"):
        model = f"models/{model}"
    endpoint = f"{config.api_base.rstrip('/')}/{model}:generateContent"
    system, contents = messages_to_gemini(messages)

    payload: dict = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
        },
    }
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    params = {"key": config.api_key}
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(
                endpoint, params=params, json=payload, timeout=timeout
            )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise ValueError(f"Gemini returned no candidates: {data}")
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts)
            if not text:
                raise ValueError(f"Gemini returned empty text: {data}")
            return text
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            logger.warning(
                "Gemini chat attempt %d/%d failed: %s", attempt, retries, exc
            )
            if attempt == retries:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"Gemini chat failed: {last_error}")
