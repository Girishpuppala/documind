from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["anthropic", "openai", "ollama", "groq"]


class Settings(BaseSettings):
    """All configuration comes from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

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

    # Groq: fast hosted open models through an OpenAI-compatible API, with a free tier (no card).
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_default_model: str = "openai/gpt-oss-120b"
    groq_free_tier: bool = True  # free tier: requests cost $0. Set false (and MODEL_PRICES) on a paid plan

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
    neighbor_chars: int = 600  # text from the passages just before/after each source (0 = off)
    # Before searching, a small model rewrites the question into the documents' own terms
    # ("h1b offer letter" -> "H-1B cap-subject petition", "OPT employer reporting requirements").
    query_rewrite: bool = True
    # Asking about specific documents: ones this small are given to the model whole (no search),
    # so "what does it say?" gets a complete answer. Broad questions about bigger documents get
    # passages spread across the whole document instead of search results.
    whole_doc_chunks: int = 20
    overview_chunks: int = 10
    answer_max_tokens: int = 1500
    rewrite_models: dict[str, str] = {"anthropic": "claude-haiku-5-5", "groq": "openai/gpt-oss-20b"}  # others use their default model

    # Reranking: flashrank = local cross-encoder (free, CPU), cohere = Cohere Rerank API, none
    rerank_provider: Literal["flashrank", "cohere", "none"] = "flashrank"
    flashrank_model: str = "ms-marco-MiniLM-L-12-v2"
    flashrank_cache_dir: str = "/data/models"
    cohere_api_key: str | None = None
    cohere_base_url: str = "https://api.cohere.com"
    cohere_rerank_model: str = "rerank-v3.5"

    max_upload_mb: int = 25
    uploads_enabled: bool = True  # turn off on a public deployment so strangers can't add documents
    # Private uploads for a public deployment: each visitor's files are visible, searchable and
    # deletable only in their own browser session, are size-limited, and expire. The shared
    # library (everything ingested from the command line) can't be changed by visitors.
    uploads_private: bool = False
    private_upload_max_mb: int = 5
    private_upload_max_chunks: int = 100  # about 60 pages: checked before any embedding is paid for
    private_uploads_per_session: int = 3
    private_upload_ttl_hours: float = 6

    # Self-check: a small model checks each answer against its sources (unsupported sentences, missing
    # conditions). Needs ANTHROPIC_API_KEY. Requests can turn it on or off with "verify".
    verify_answers: bool = False
    verify_model: str = "claude-haiku-5-5"
    # The "auto" route: answer with a free model first, check it, and only if the check fails (or the
    # free model is busy) answer with the stronger one.
    auto_first: ProviderName = "groq"
    auto_fallback: ProviderName = "anthropic"

    # Web search fallback (Claude's web search tool): when the documents don't answer, the person
    # can ask DocuMind to search official U.S. government websites instead. Needs ANTHROPIC_API_KEY.
    web_search: bool = True
    web_search_model: str | None = None  # default: the Claude default model
    web_search_max_uses: int = 2  # searches per question
    web_search_max_tokens: int = 1200
    web_search_price: float = 0.01  # USD per search ($10 per 1,000), on top of tokens
    web_search_per_day: int = 0  # all visitors together (0 = no extra cap); a public site should set one
    web_search_domains: list[str] = ["uscis.gov", "state.gov", "dhs.gov", "ice.gov", "cbp.gov", "dol.gov",
                                     "justice.gov", "federalregister.gov", "ecfr.gov", "usa.gov"]

    # Langfuse tracing: off unless both keys are set. Use the URL of the region your Langfuse
    # account is in: US https://us.cloud.langfuse.com, EU https://cloud.langfuse.com, or your own.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = Field("https://us.cloud.langfuse.com",  # Langfuse's own docs call it LANGFUSE_BASE_URL
                               validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "langfuse_host"))
    langfuse_environment: str = "local"  # shows up in Langfuse, e.g. "local" vs "production"

    # Rate limiting (0 = off). Turn these on for a public deployment: every question costs money.
    rate_limit_per_minute: int = 0  # per visitor (IP address)
    rate_limit_per_day: int = 0  # per visitor
    rate_limit_global_per_day: int = 0  # all visitors together: a hard cap on your daily spend

    # USD per 1M tokens: [input, output]. Ollama is always free. Checked December 2026 against
    # platform.claude.com/docs/en/about-claude/pricing and developers.openai.com/api/docs/pricing.
    # Prices change: override with MODEL_PRICES='{"model-name": [input, output]}'.
    model_prices: dict[str, list[float]] = {
        "claude-sonnet-5-5": [2.0, 10.0],
        "claude-opus-5-5": [4.0, 20.0],
        "claude-haiku-5-5": [0.10, 0.50],  # prompts over 100k tokens cost more; DocuMind's are far smaller
        "claude-fable-5-2": [8.0, 40.0],
        "gpt-5.6-sol": [4.0, 20.0],
        "text-embedding-3-small": [0.02, 0.0],
    }


@lru_cache
def get_settings() -> Settings:
    return Settings()
