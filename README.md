# rag-core

Shared RAG components for AI-powered applications. Extracted from [it-helper](https://github.com/spagno-lab/it-helper) for reuse across projects.

## Components

### LLM Providers (`rag_core.llm`)
- **LLMProvider** — Abstract base class for all LLM backends
- **LlamaCppProvider** — llama.cpp server (OpenAI-compatible)
- **AnthropicProvider** — Anthropic Claude SDK
- **OpenAIProvider** — OpenAI / compatible endpoints
- **LLMRouter** — Failover chain across multiple providers
- **VisionAnalyzer** — Image analysis via VL models
- **create_client / create_router** — Factory functions

### RAG (`rag_core.rag`)
- **EmbeddingModel** — sentence-transformers wrapper with lazy loading
- **VectorStore** — ChromaDB wrapper with cosine similarity search
- **BaseRAGEngine** — RAG pipeline (retrieve → augment → generate)

### Storage (`rag_core.storage`)
- **S3Storage** — S3-compatible object storage (Garage, MinIO, AWS)

### Search (`rag_core.search`)
- **WebSearcher** — SearXNG web search client

### Security (`rag_core.security`)
- Path/filename sanitization with traversal protection
- S3 key sanitization (while-loop for nested `..`)
- HMAC callback signing/verification
- Per-key rate limiting with cleanup

## Installation

```bash
# From GitHub (private repo)
pip install "rag-core @ git+https://github.com/spagno-lab/rag-core.git"

# Local development
pip install -e ".[dev]"
```

## Usage

```python
from rag_core.llm import create_router, LLMRouter
from rag_core.rag import VectorStore, EmbeddingModel, BaseRAGEngine
from rag_core.storage import S3Storage
from rag_core.search import WebSearcher
from rag_core.security import sanitize_filename, sanitize_s3_key, RateLimiter
```

## Configuration

LLM chain via environment variable:
```bash
LLM_CHAIN='[{"provider":"llama_cpp","model":"qwen3","base_url":"http://192.168.2.182:1234"}]'
```

## License

MIT
