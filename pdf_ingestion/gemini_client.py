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


def _error_message(response) -> str:
    """The API's own error text, which never includes the key."""
    try:
        return (response.json().get("error") or {}).get("message", "")
    except ValueError:
        return ""


def call_gemini_chat(
    messages: list[dict],
    config: GeminiConfig,
    *,
    temperature: float = 0.0,
    json_mode: bool = True,
    retries: int = 3,
    timeout: int = 180,
    max_output_tokens: int | None = None,
    thinking_level: str | None = None,
    retry_on_timeout: bool = True,
) -> str:
    """
    Call Gemini generateContent and return the text response.

    ``max_output_tokens`` bounds the response, thinking included, and
    ``thinking_level`` sets how much Gemini 3 models reason first (they
    default to high, which delays the first output token). With
    ``retry_on_timeout`` False, a read timeout is not retried: a generation
    that was too slow once is slow again, so waiting out the full timeout
    repeatedly only multiplies the delay.
    """
    config.require_chat()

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
    if max_output_tokens is not None:
        payload["generationConfig"]["maxOutputTokens"] = max_output_tokens
    if thinking_level is not None:
        payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": thinking_level}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    # The key travels in a header, never in the URL, so it cannot surface in
    # exception text or logs.
    headers = {"x-goog-api-key": config.api_key}
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        started = time.monotonic()
        try:
            response = requests.post(
                endpoint, headers=headers, json=payload, timeout=timeout
            )
            # A rejected request (bad model name, bad key, unknown field)
            # fails the same way every time; only rate limits and server
            # errors are retried.
            if 400 <= response.status_code < 500 and response.status_code != 429:
                detail = _error_message(response)
                raise RuntimeError(
                    f"Gemini generateContent rejected the request (HTTP {response.status_code}"
                    f"{': ' + detail if detail else ''})"
                )
            response.raise_for_status()
            data = response.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise ValueError(f"Gemini returned no candidates: {data}")
            finish = candidates[0].get("finishReason")
            usage = data.get("usageMetadata") or {}
            logger.info(
                "Gemini chat %s: %.1fs, finish=%s, prompt=%s thoughts=%s output=%s tokens",
                config.chat_model, time.monotonic() - started, finish,
                usage.get("promptTokenCount"), usage.get("thoughtsTokenCount"),
                usage.get("candidatesTokenCount"),
            )
            if finish == "MAX_TOKENS":
                # Deterministic for the same input and limit: not retried.
                raise RuntimeError(
                    f"Gemini stopped at maxOutputTokens={max_output_tokens} "
                    f"(thoughts={usage.get('thoughtsTokenCount')}, output={usage.get('candidatesTokenCount')})"
                )
            parts = candidates[0].get("content", {}).get("parts") or []
            text = "".join(part.get("text", "") for part in parts)
            if not text:
                raise ValueError(f"Gemini returned empty text: {data}")
            return text
        except requests.ReadTimeout as exc:
            last_error = exc
            logger.warning(
                "Gemini chat attempt %d/%d timed out after %ss", attempt, retries, timeout
            )
            if not retry_on_timeout or attempt == retries:
                break
            time.sleep(2**attempt)
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            last_error = exc
            logger.warning(
                "Gemini chat attempt %d/%d failed: %s", attempt, retries, exc
            )
            if attempt == retries:
                break
            time.sleep(2**attempt)
    raise RuntimeError(f"Gemini chat failed: {last_error}")
