"""
Environment-driven configuration.

Every host, credential, and tuning parameter is read from the environment so
the same code runs against a local stack or a shared one with no edits. A .env
file at the project root is loaded first, which is what makes a fresh clone
configurable without exporting anything by hand.

Where a value decides which database is written or which model fills the
index, there is no default: an unset value fails with the variable's name
rather than silently connecting somewhere or embedding with another model.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

# Anchored to the project root rather than the working directory, so the CLI
# behaves the same whichever directory it is invoked from. Real environment
# variables win, which keeps CI and container overrides working.
load_dotenv(ENV_FILE, override=False)

# .env.example ships values starting with this, which must be replaced.
PLACEHOLDER_PREFIX = "__FILL"


class ConfigurationError(Exception):
    """Required configuration is missing; the message names the variables, never their values."""


def is_unset(value: str | None) -> bool:
    """Empty, or still the placeholder from .env.example."""
    return not value or value.strip().startswith(PLACEHOLDER_PREFIX)


def _missing_message(what: str, names: list[str]) -> str:
    return (
        f"{what} is not configured: set {', '.join(names)} in {ENV_FILE.name} "
        "(see .env.example) or in the environment"
    )


class VectorDBConfig(BaseModel):
    # default_factory reads the environment at construction time, so a test
    # (or a caller) that sets VECTORDB_* after import still takes effect when
    # it builds a fresh VectorDBConfig().
    host: str = Field(default_factory=lambda: os.getenv("VECTORDB_HOST", ""))
    port: int = Field(
        default_factory=lambda: int(os.getenv("VECTORDB_PORT", "5432"))
    )
    dbname: str = Field(default_factory=lambda: os.getenv("VECTORDB_NAME", ""))
    user: str = Field(default_factory=lambda: os.getenv("VECTORDB_USER", ""))
    # May be empty for a server using trust authentication.
    password: str = Field(default_factory=lambda: os.getenv("VECTORDB_PASSWORD", ""))

    def missing(self) -> list[str]:
        """Names of required database settings that are unset or still placeholders."""
        names = [
            name
            for name, value in (
                ("VECTORDB_HOST", self.host),
                ("VECTORDB_NAME", self.dbname),
                ("VECTORDB_USER", self.user),
            )
            if is_unset(value)
        ]
        if self.password and is_unset(self.password):
            names.append("VECTORDB_PASSWORD")
        return names

    def require(self) -> None:
        names = self.missing()
        if names:
            raise ConfigurationError(_missing_message("The database", names))


class GeminiConfig(BaseModel):
    """Google Gemini API settings for embeddings and chat."""

    api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    api_base: str = Field(
        default_factory=lambda: os.getenv(
            "GEMINI_API_BASE",
            "https://generativelanguage.googleapis.com/v1beta",
        )
    )
    # No defaults: a fallback model is how a retired one (text-embedding-004)
    # kept being used, and vectors from different models are incompatible, so
    # the whole index must come from one deliberately chosen EMBEDDING_MODEL.
    embedding_model: str = Field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", ""))
    chat_model: str = Field(default_factory=lambda: os.getenv("CHAT_MODEL", ""))

    def missing_for_embedding(self) -> list[str]:
        return [
            name
            for name, value in (("GEMINI_API_KEY", self.api_key), ("EMBEDDING_MODEL", self.embedding_model))
            if is_unset(value)
        ]

    def missing_for_chat(self) -> list[str]:
        return [
            name
            for name, value in (("GEMINI_API_KEY", self.api_key), ("CHAT_MODEL", self.chat_model))
            if is_unset(value)
        ]

    def require_embedding(self) -> None:
        names = self.missing_for_embedding()
        if names:
            raise ConfigurationError(_missing_message("Gemini embedding", names))

    def require_chat(self) -> None:
        names = self.missing_for_chat()
        if names:
            raise ConfigurationError(_missing_message("Gemini chat", names))


class IngestionConfig(BaseModel):
    chunk_size_tokens: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE_TOKENS", "384"))
    )
    chunk_overlap_tokens: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP_TOKENS", "64"))
    )
    metadata_max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("METADATA_MAX_TOKENS", "4000"))
    )


# Module-level singletons for the CLI. Built after load_dotenv so a project-root
# .env is already visible. Call sites that need a different host after changing
# os.environ should construct a fresh VectorDBConfig() themselves.
vectordb_config = VectorDBConfig()
gemini_config = GeminiConfig()
ingestion_config = IngestionConfig()
