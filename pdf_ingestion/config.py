from __future__ import annotations

import os

from pydantic import BaseModel


class VectorDBConfig(BaseModel):
    host: str = os.getenv("VECTORDB_HOST", "192.168.11.201")
    port: int = int(os.getenv("VECTORDB_PORT", "5432"))
    dbname: str = os.getenv("VECTORDB_NAME", "vectordb")
    user: str = os.getenv("VECTORDB_USER", "postgres")
    password: str = os.getenv("VECTORDB_PASSWORD", "postgres")

    @property
    def connection_url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.dbname}"


class OllamaConfig(BaseModel):
    base_url: str = os.getenv("OLLAMA_BASE_URL", "http://192.168.11.201:11434")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    chat_model: str = os.getenv("CHAT_MODEL", "llama3.2")


class IngestionConfig(BaseModel):
    chunk_size_tokens: int = int(os.getenv("CHUNK_SIZE_TOKENS", "384"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "64"))
    metadata_max_tokens: int = int(os.getenv("METADATA_MAX_TOKENS", "4000"))


vectordb_config = VectorDBConfig()
ollama_config = OllamaConfig()
ingestion_config = IngestionConfig()
