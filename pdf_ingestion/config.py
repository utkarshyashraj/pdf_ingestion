"""
Environment-driven configuration.

Every host, credential, and tuning parameter is read from the environment so
the same code runs against a local stack or a shared one with no edits. A .env
file at the project root is loaded first, which is what makes a fresh clone
configurable without exporting anything by hand.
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

# Shared Postgres host used by the team. Override in .env only when pointing at
# a different machine.
DEFAULT_HOST = "192.168.11.201"


class VectorDBConfig(BaseModel):
    # default_factory reads the environment at construction time, so a test
    # (or a caller) that sets VECTORDB_* after import still takes effect when
    # it builds a fresh VectorDBConfig().
    host: str = Field(
        default_factory=lambda: os.getenv("VECTORDB_HOST", DEFAULT_HOST)
    )
    port: int = Field(
        default_factory=lambda: int(os.getenv("VECTORDB_PORT", "5432"))
    )
    dbname: str = Field(
        default_factory=lambda: os.getenv("VECTORDB_NAME", "vectordb")
    )
    user: str = Field(
        default_factory=lambda: os.getenv("VECTORDB_USER", "postgres")
    )
    password: str = Field(
        default_factory=lambda: os.getenv("VECTORDB_PASSWORD", "postgres")
    )

    @property
    def connection_url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.dbname}"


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
    embedding_model: str = Field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "text-embedding-004"
        )
    )
    chat_model: str = Field(
        default_factory=lambda: os.getenv("CHAT_MODEL", "gemini-2.0-flash")
    )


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
