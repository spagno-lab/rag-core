"""Shared base configuration for RAG-powered applications.

Downstream apps should subclass :class:`BaseAppSettings` and add their own
fields.  Common settings (embedding model, ChromaDB, S3, SearXNG, rate
limiting, server) are defined here to avoid duplication.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class BaseAppSettings(BaseSettings):
    """Common configuration fields shared by all rag-core consumers.

    Subclass this in your application and add app-specific fields.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # --- Telegram ---
    telegram_bot_token: str = ""
    admin_user_ids: str = ""

    # --- LLM Chain (JSON array) ---
    llm_chain: str = '[{"provider":"llama_cpp","model":"default","base_url":"http://localhost:8080"}]'

    # --- Embeddings ---
    embedding_model: str = "all-MiniLM-L6-v2"

    # --- ChromaDB ---
    chroma_persist_dir: str = "./chroma_data"

    # --- S3 Storage ---
    s3_endpoint_url: str = ""
    s3_bucket: str = ""
    s3_access_key: str = ""
    s3_secret_key: str = ""

    # --- Web Search (SearXNG) ---
    searxng_url: str = "http://172.17.0.1:8080"

    # --- Rate Limiting ---
    rate_limit_messages: int = 20
    rate_limit_window_seconds: int = 60

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"

    # --- RAG ---
    rag_top_k: int = 5
    rag_similarity_threshold: float = 0.3

    @property
    def admin_ids(self) -> set[int]:
        """Parse admin user IDs from comma-separated string.

        Security: silently skips malformed entries (non-integer values)
        rather than raising an exception, to avoid crashing on bad config.
        """
        if not self.admin_user_ids.strip():
            return set()
        ids: set[int] = set()
        for token in self.admin_user_ids.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                ids.add(int(token))
            except ValueError:
                pass  # Security: ignore malformed entries rather than crashing
        return ids

    @property
    def s3_enabled(self) -> bool:
        """Return True if S3 storage is configured."""
        return bool(self.s3_endpoint_url)
