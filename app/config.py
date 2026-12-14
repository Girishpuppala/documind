from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["anthropic", "openai", "ollama"]


class Settings(BaseSettings):
    """All configuration comes from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # API
    documind_api_key: str | None = None  # if set, clients send "Authorization: Bearer <key>"
    request_timeout: float = 120.0
    log_level: str = "INFO"
    default_provider: ProviderName = "ollama"

    # Database (Postgres + pgvector)
    database_url: str = "postgresql://postgres:postgres@db:5432/documind"

    # Chat providers
    anthropic_api_key: str | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2023-06-01"
    anthropic_default_model: str = "claude-sonnet-5-5"
    anthropic_default_max_tokens: int = 1024

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_default_model: str = "gpt-5.6-sol"

    ollama_base_url: str = "http://ollama:11434"
    ollama_default_model: str = "llama3.2"
    ollama_enabled: bool = True

    # Embeddings. Anthropic has no embeddings API, so it's Ollama (free) or OpenAI.
    embed_provider: Literal["ollama", "openai"] = "ollama"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768  # nomic-embed-text = 768, text-embedding-3-small = 1536
    embed_batch_size: int = 32

    # Chunking (tokens are estimated: 1 token ~ 0.75 words)
    chunk_tokens: int = 600
    chunk_overlap: float = 0.12  # 12% of each chunk repeats in the next one

    # Retrieval
    candidates: int = 20  # results taken from each of vector search and keyword search
    rerank_candidates: int = 20  # fused results passed to the reranker
    top_k: int = 5  # chunks given to the model as sources
    rrf_k: int = 60  # Reciprocal Rank Fusion constant

    # Reranking: flashrank = local cross-encoder (free, CPU), cohere = Cohere Rerank API, none
    rerank_provider: Literal["flashrank", "cohere", "none"] = "flashrank"
    flashrank_model: str = "ms-marco-MiniLM-L-12-v2"
    flashrank_cache_dir: str = "/data/models"
    cohere_api_key: str | None = None
    cohere_base_url: str = "https://api.cohere.com"
    cohere_rerank_model: str = "rerank-v3.5"

    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
