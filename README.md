# rag-core

**Shared RAG components for AI-powered applications.**

`rag-core` is a production-ready Python library that provides the building blocks for Retrieval-Augmented Generation (RAG) pipelines. It is extracted from [it-helper](https://github.com/spagno-lab/it-helper) and [doc-hub](https://github.com/spagno-lab/doc-hub) for reuse across projects, with a focus on **security**, **testability**, and **extensibility**.

Dependency updates inherit the shared `spagno-lab/renovate-config` policy;
project-specific exceptions remain in `renovate.json`.

---

## Features

- 🔀 **Multi-provider LLM routing** with automatic failover (Anthropic, OpenAI, llama.cpp, Ollama, LM Studio, GitHub Copilot)
- 🗄️ **ChromaDB vector store** with cosine similarity search, backup/restore, and export/import
- 🔍 **Web search** via SearXNG with SSRF protection and prompt injection sanitization
- ☁️ **S3-compatible storage** (Garage, MinIO, AWS S3) with path traversal protection
- 🔒 **Security utilities**: HMAC signing, rate limiting, path sanitization, input truncation
- ⚙️ **Shared configuration** base via pydantic-settings

---

## Installation

```bash
# Install from GitHub (tagged release)
pip install git+https://github.com/spagno-lab/rag-core.git@v1.0.0

# Local development
git clone https://github.com/spagno-lab/rag-core.git
cd rag-core
pip install -e ".[dev]"
```

---

## Quick Start

```python
import asyncio
from rag_core.llm import create_router
from rag_core.rag import VectorStore, EmbeddingModel, BaseRAGEngine

async def main():
    # 1. Set up embedding model and vector store
    embedding = EmbeddingModel("all-MiniLM-L6-v2")
    vs = VectorStore("./chroma_data", "my_collection", embedding)

    # 2. Add some documents
    vs.add_documents(
        ids=["doc1", "doc2"],
        documents=["Python is a high-level programming language.", "FastAPI is a modern web framework."],
        metadatas=[{"source": "docs", "topic": "python"}, {"source": "docs", "topic": "fastapi"}],
    )

    # 3. Set up LLM router with failover
    router = create_router([
        {"provider": "ollama", "model": "qwen2.5:7b", "base_url": "http://localhost:11434"},
        {"provider": "llama_cpp", "model": "default", "base_url": "http://localhost:8080"},
    ])

    # 4. Build and query the RAG engine
    engine = BaseRAGEngine(vectorstore=vs, llm=router)
    result = await engine.query("What is Python?")
    print(result.answer)
    print(f"Confidence: {result.confidence:.2%}")

asyncio.run(main())
```

---

## Architecture

```
rag_core/
├── config.py            # BaseAppSettings (pydantic-settings)
├── security.py          # Sanitization, HMAC, rate limiting
├── llm/
│   ├── base.py          # LLMProvider abstract base
│   ├── factory.py       # create_client(), create_router()
│   ├── router.py        # LLMRouter (failover chain)
│   ├── anthropic.py     # Anthropic Claude
│   ├── openai.py        # OpenAI / compatible endpoints
│   ├── ollama.py        # Ollama local server
│   ├── llama_cpp.py     # llama.cpp server
│   ├── lmstudio.py      # LM Studio
│   ├── copilot.py       # GitHub Copilot
│   └── vision.py        # Vision-language model analyzer
├── rag/
│   ├── embeddings.py    # EmbeddingModel (sentence-transformers)
│   ├── vectorstore.py   # VectorStore (ChromaDB)
│   └── engine.py        # BaseRAGEngine (query pipeline)
├── search/
│   └── web.py           # WebSearcher (SearXNG)
└── storage/
    └── s3.py            # S3Storage (S3-compatible)
```

### Module overview

| Module | Description |
|--------|-------------|
| `rag_core.llm` | LLM providers + failover router. Use `create_router()` for automatic failover. |
| `rag_core.rag` | Vector store wrapper, embedding model, and base RAG engine. |
| `rag_core.search` | SearXNG web search client with SSRF protection. |
| `rag_core.storage` | S3-compatible storage with path validation. |
| `rag_core.security` | All security utilities (sanitization, HMAC, rate limiting). |
| `rag_core.config` | `BaseAppSettings` — subclass for your app's config. |

---

## Configuration

Subclass `BaseAppSettings` to add your application's config:

```python
from rag_core.config import BaseAppSettings

class AppSettings(BaseAppSettings):
    my_service_url: str = "http://localhost:9000"
    feature_flag: bool = False

settings = AppSettings()  # reads from env / .env file
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_CHAIN` | (llama.cpp default) | JSON array of LLM provider configs |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model name |
| `CHROMA_PERSIST_DIR` | `./chroma_data` | ChromaDB data directory |
| `SEARXNG_URL` | `http://172.17.0.1:8080` | SearXNG instance URL |
| `S3_ENDPOINT_URL` | (empty) | S3-compatible endpoint |
| `S3_BUCKET` | (empty) | S3 bucket name |
| `S3_ACCESS_KEY` | (empty) | S3 access key |
| `S3_SECRET_KEY` | (empty) | S3 secret key |
| `ADMIN_USER_IDS` | (empty) | Comma-separated Telegram admin IDs |
| `RATE_LIMIT_MESSAGES` | `20` | Max requests per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Rate limit window in seconds |
| `ANTHROPIC_API_KEY` | (env) | Anthropic API key |
| `OPENAI_API_KEY` | (env) | OpenAI API key |
| `GITHUB_COPILOT_TOKEN` | (env) | GitHub Copilot token |

---

## LLM Chain configuration

The `LLM_CHAIN` env var accepts a JSON array of providers. The first healthy provider is used; failed providers are skipped automatically:

```bash
# Single provider
LLM_CHAIN='[{"provider":"ollama","model":"qwen2.5:7b","base_url":"http://localhost:11434"}]'

# Failover chain (Ollama → llama.cpp → Anthropic)
LLM_CHAIN='[
  {"provider":"ollama","model":"qwen2.5:7b","base_url":"http://localhost:11434"},
  {"provider":"llama_cpp","model":"default","base_url":"http://192.168.1.100:8080"},
  {"provider":"anthropic","model":"claude-3-5-haiku-20241022"}
]'
```

Supported providers: `ollama`, `llama_cpp`, `lmstudio`, `openai`, `anthropic`, `copilot`

---

## Security features

`rag-core` v1.0.0 includes comprehensive security hardening:

### Input validation
- **`sanitize_filename(name)`** — Strips path traversal sequences, control characters, null bytes; normalizes Unicode.
- **`sanitize_category(cat)`** — Allowlist-based: only `[a-z0-9-]` allowed.
- **`sanitize_s3_key(key)`** — Removes `..`, double slashes, leading slashes, and non-safe characters.
- **`truncate_input(text, max_len)`** — Truncates free-text inputs before LLM processing (default 4000 chars).
- **`validate_path_under(path, base_dir)`** — Ensures a resolved path stays within a base directory.

### SSRF protection
- **`is_ssrf_safe_url(url)`** — Blocks private IPs (RFC 1918), loopback, link-local, multicast, and internal TLDs (`.local`, `.internal`, `.lan`). Enforces `http/https` only.
- **`WebSearcher`** — Validates the SearXNG URL scheme at construction time.

### HMAC callback signing
- **`make_signed_callback(prefix, payload, secret, user_id)`** — Signs callbacks with HMAC-SHA256 (full 64-char digest, no truncation) + timestamp bucket to prevent replay attacks.
- **`verify_signed_callback(callback_data, prefix, secret)`** — Constant-time comparison (`hmac.compare_digest`) to prevent timing attacks. Rejects expired buckets (TTL: 5 minutes).

### Rate limiting
- **`RateLimiter(max_requests, window_seconds)`** — Per-key sliding window rate limiter with periodic cleanup to prevent unbounded memory growth.

### Prompt injection defense
- **`sanitize_web_results(text)`** — Strips known prompt injection patterns from untrusted web search content before passing to LLMs.

### Resource limits
- S3 downloads: 512 MB max (configurable per call)
- S3 uploads: 512 MB max (configurable per call)
- VectorStore import: 1M documents max
- LLM query: 4000 character max input
- Web search query: 500 character max
- History: last 10 messages only

---

## Extending the RAG Engine

Subclass `BaseRAGEngine` to customize the pipeline:

```python
from rag_core.rag.engine import BaseRAGEngine

class MyRAGEngine(BaseRAGEngine):
    def build_system_prompt(self) -> str:
        return "You are an IT support assistant. Answer based only on the documentation provided."

    def build_rag_context(self, docs: list[dict]) -> str:
        # Custom formatting
        if not docs:
            return "No documentation found. Ask the user to upload relevant files."
        return "\n\n".join(
            f"**{doc.get('source', 'Unknown')}**\n{doc['content']}"
            for doc in docs
        )
```

---

## Development

```bash
# Run tests
.venv/bin/pytest tests/ -v

# Run with coverage
.venv/bin/pytest tests/ --cov=rag_core --cov-report=term-missing

# Lint
.venv/bin/python -m ruff check rag_core/
```

### Test coverage

Tests are organized by module:

| File | Coverage |
|------|----------|
| `tests/test_security.py` | All security functions: sanitize, HMAC, rate limiter, SSRF, truncation |
| `tests/test_vectorstore.py` | VectorStore: add, search, delete, export/import, backup/restore |
| `tests/test_llm.py` | LLM factory, router failover, all providers |
| `tests/test_engine.py` | BaseRAGEngine: query, history, prompt injection defense |
| `tests/test_web_search.py` | WebSearcher: mocked httpx, SSRF validation |
| `tests/test_s3.py` | S3Storage: upload/download with size limits, path traversal |
| `tests/test_config.py` | BaseAppSettings: defaults, env vars, admin_ids |
| `tests/test_embeddings.py` | EmbeddingModel: lazy loading, encode |

---

## License

MIT — see [LICENSE](LICENSE) for details.
