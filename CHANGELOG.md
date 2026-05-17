# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-05-17

First stable release. Extracted from `it-helper` and `doc-hub`, hardened for production use.

### Added

**LLM providers (`rag_core.llm`)**
- `LLMProvider` — Abstract base class for all LLM backends
- `LLMRouter` — Failover chain: tries each provider in order, raises `AllProvidersFailedError` only when all fail
- `create_client()` — Instantiate any provider by name
- `create_router()` — Build a failover router from a list or `LLM_CHAIN` env variable
- `AnthropicProvider` — Claude SDK with streaming support
- `OpenAIProvider` — OpenAI SDK (any compatible endpoint)
- `LlamaCppProvider` — llama.cpp server via OpenAI-compatible API
- `OllamaProvider` — Ollama local server
- `LMStudioProvider` — LM Studio local server
- `CopilotProvider` — GitHub Copilot API
- `VisionAnalyzer` — Image analysis via VL model (base64 input, chat completions)

**RAG (`rag_core.rag`)**
- `EmbeddingModel` — sentence-transformers wrapper with lazy model loading and caching
- `VectorStore` — ChromaDB wrapper with cosine similarity, pagination, metadata filters
  - `add_documents()` / `delete_documents()` / `delete_by_metadata()`
  - `search()` with similarity threshold filtering
  - `export_to_json()` / `import_from_json()` with schema + size validation
  - `backup_to_s3()` / `restore_from_s3()`
- `BaseRAGEngine` — Full RAG pipeline (retrieve → build context → generate)
  - `query()` with history, metadata filters, and confidence scoring
  - `build_system_prompt()` / `build_rag_context()` — override to customise
  - `sanitize_web_results()` — strips prompt injection patterns from untrusted content

**Storage (`rag_core.storage`)**
- `S3Storage` — S3-compatible object storage (Garage, MinIO, AWS)
  - Upload/download text, JSON, individual files
  - Bulk upload/download with path traversal protection
  - 512 MB default size limit on uploads and downloads
  - All S3 keys sanitized via `sanitize_s3_key()`

**Search (`rag_core.search`)**
- `WebSearcher` — SearXNG web search client
  - Async `search()` and `search_and_summarize()` methods
  - Query truncation (500 char max) and result count clamping
  - URL scheme validation at construction time

**Security (`rag_core.security`)**
- `sanitize_filename()` — Path traversal + control character stripping, Unicode normalization
- `sanitize_category()` — Strict allowlist `[a-z0-9-]`
- `sanitize_s3_key()` — Removes `..`, double slashes, leading slashes
- `validate_path_under()` — Resolves symlinks before path containment check
- `is_ssrf_safe_url()` — Blocks private/loopback/internal/non-HTTP URLs
- `truncate_input()` — Caps free-text inputs before LLM/search processing
- `sign_callback()` — HMAC-SHA256 (full 64-char digest, no truncation)
- `make_signed_callback()` / `verify_signed_callback()` — Timestamp-bucketed callbacks with constant-time comparison
- `RateLimiter` — Per-key sliding window rate limiter with automatic stale-bucket cleanup

**Configuration (`rag_core.config`)**
- `BaseAppSettings` — pydantic-settings base with all shared fields
  - LLM chain, embeddings, ChromaDB, S3, SearXNG, rate limiting, server, RAG params
  - `admin_ids` property: robust comma-separated integer parsing (ignores malformed entries)
  - `s3_enabled` property

### Security hardening

- HMAC signatures use full SHA-256 hex digest (no truncation weakening)
- `verify_signed_callback()` uses `hmac.compare_digest` to prevent timing attacks
- Expired/replayed callbacks rejected via timestamp bucket validation
- `sanitize_filename()` strips control characters (incl. `\x00`, `\n`)
- `sanitize_category()` uses explicit allowlist (fixed regex escaping issue)
- `BaseRAGEngine.query()` truncates inputs and clamps `top_k`/`threshold`
- `VectorStore.import_from_json()` validates schema, array lengths, and document count before processing
- `S3Storage.download_text()` / `upload_text()` enforce 512 MB size limits
- `WebSearcher.__init__()` validates URL scheme at construction time

### Tests

- 251 passing tests covering all modules
- `tests/test_security.py` — comprehensive security function coverage
- `tests/test_vectorstore.py` — VectorStore operations and import/export validation
- `tests/test_llm.py` — Router failover, factory, all provider instantiation
- `tests/test_engine.py` — RAG pipeline, prompt injection defense, history handling
- `tests/test_web_search.py` — WebSearcher with mocked httpx
- `tests/test_s3.py` — S3Storage with mocked boto3
- `tests/test_config.py` — BaseAppSettings configuration
- `tests/test_embeddings.py` — EmbeddingModel lazy loading

---

## [0.4.0] — 2026-05-17

- Initial internal extraction from `it-helper`
- Core LLM providers, vector store, S3, search, security utilities
