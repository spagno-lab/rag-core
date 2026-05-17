"""Tests for LLM providers, router, and factory."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from rag_core.llm.base import LLMProvider
from rag_core.llm.factory import create_client, create_router
from rag_core.llm.router import AllProvidersFailedError, LLMRouter


class FakeProvider(LLMProvider):
    """Test provider that returns a fixed response or raises."""

    def __init__(self, name: str, response: str = "ok", fail: bool = False):
        self._name = name
        self._response = response
        self._fail = fail
        self.call_count = 0

    @property
    def name(self) -> str:
        return self._name

    async def chat(self, messages, system=None):
        self.call_count += 1
        if self._fail:
            raise RuntimeError(f"{self._name} failed")
        return self._response

    async def stream(self, messages, system=None):
        self.call_count += 1
        if self._fail:
            raise RuntimeError(f"{self._name} stream failed")
        yield self._response

    async def health_check(self) -> bool:
        return not self._fail


class TestLLMRouter:
    @pytest.mark.asyncio
    async def test_first_provider_succeeds(self):
        router = LLMRouter([FakeProvider("a", "hello"), FakeProvider("b", "world")])
        result = await router.chat([{"role": "user", "content": "test"}])
        assert result == "hello"

    @pytest.mark.asyncio
    async def test_failover_to_second(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", "fallback"),
        ])
        result = await router.chat([{"role": "user", "content": "test"}])
        assert result == "fallback"

    @pytest.mark.asyncio
    async def test_failover_chain(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", fail=True),
            FakeProvider("c", "third"),
        ])
        result = await router.chat([{"role": "user", "content": "test"}])
        assert result == "third"

    @pytest.mark.asyncio
    async def test_all_fail_raises(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", fail=True),
        ])
        with pytest.raises(AllProvidersFailedError):
            await router.chat([{"role": "user", "content": "test"}])

    @pytest.mark.asyncio
    async def test_all_fail_error_mentions_providers(self):
        router = LLMRouter([FakeProvider("provider-x", fail=True)])
        with pytest.raises(AllProvidersFailedError, match="provider-x"):
            await router.chat([])

    def test_empty_chain_raises(self):
        with pytest.raises(ValueError):
            LLMRouter([])

    def test_name_includes_all_providers(self):
        router = LLMRouter([FakeProvider("a"), FakeProvider("b")])
        assert "a" in router.name
        assert "b" in router.name

    def test_chain_property(self):
        providers = [FakeProvider("a"), FakeProvider("b")]
        router = LLMRouter(providers)
        chain = router.chain
        assert len(chain) == 2
        # Modifying the returned list doesn't affect the router
        chain.clear()
        assert len(router.chain) == 2

    @pytest.mark.asyncio
    async def test_health_check_true_if_any_healthy(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", fail=False),
        ])
        assert await router.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_false_if_all_unhealthy(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
        ])
        assert await router.health_check() is False

    @pytest.mark.asyncio
    async def test_stream_first_provider(self):
        router = LLMRouter([FakeProvider("a", "hello")])
        tokens = []
        async for token in router.stream([{"role": "user", "content": "x"}]):
            tokens.append(token)
        assert "hello" in tokens

    @pytest.mark.asyncio
    async def test_stream_failover(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", "fallback_token"),
        ])
        tokens = []
        async for token in router.stream([]):
            tokens.append(token)
        assert "fallback_token" in tokens

    @pytest.mark.asyncio
    async def test_stream_all_fail_raises(self):
        router = LLMRouter([FakeProvider("a", fail=True)])
        with pytest.raises(AllProvidersFailedError):
            async for _ in router.stream([]):
                pass

    @pytest.mark.asyncio
    async def test_only_first_provider_called_on_success(self):
        a = FakeProvider("a", "ok")
        b = FakeProvider("b", "ok")
        router = LLMRouter([a, b])
        await router.chat([])
        assert a.call_count == 1
        assert b.call_count == 0


class TestFactory:
    def test_create_llama_cpp(self):
        client = create_client("llama_cpp", "test-model", "http://localhost:8080")
        assert "llama_cpp" in client.name
        assert "test-model" in client.name

    def test_create_ollama(self):
        client = create_client("ollama", "llama3", "http://localhost:11434")
        assert "ollama" in client.name

    def test_create_lmstudio(self):
        client = create_client("lmstudio", "local-model", "http://localhost:1234")
        assert "lmstudio" in client.name

    def test_create_openai(self):
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            client = create_client("openai", "gpt-4o")
        assert "openai" in client.name

    def test_create_anthropic(self):
        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
            client = create_client("anthropic", "claude-3-5-sonnet-20241022")
        assert "anthropic" in client.name

    def test_create_copilot(self):
        with patch.dict("os.environ", {"GITHUB_COPILOT_TOKEN": "test-token"}):
            client = create_client("copilot", "gpt-4")
        assert "copilot" in client.name

    def test_unknown_provider_raises(self):
        with pytest.raises(ValueError, match="Unknown"):
            create_client("nonexistent", "model")

    def test_case_insensitive_provider(self):
        client = create_client("LLAMA_CPP", "model", "http://localhost:8080")
        assert "llama_cpp" in client.name

    def test_create_router_from_list(self):
        chain = [
            {"provider": "llama_cpp", "model": "m1", "base_url": "http://localhost:8080"},
        ]
        router = create_router(chain)
        assert isinstance(router, LLMRouter)
        assert len(router.chain) == 1

    def test_create_router_from_env(self):
        env_val = '[{"provider":"llama_cpp","model":"test","base_url":"http://localhost:8080"}]'
        with patch.dict("os.environ", {"LLM_CHAIN": env_val}):
            router = create_router()
        assert isinstance(router, LLMRouter)

    def test_create_router_invalid_json_raises(self):
        with patch.dict("os.environ", {"LLM_CHAIN": "not-json"}):
            with pytest.raises(ValueError, match="not valid JSON"):
                create_router()

    def test_create_router_missing_provider_key_raises(self):
        chain = [{"model": "m1"}]  # Missing 'provider'
        with pytest.raises(ValueError, match="provider"):
            create_router(chain)

    def test_create_router_missing_model_key_raises(self):
        chain = [{"provider": "llama_cpp"}]  # Missing 'model'
        with pytest.raises(ValueError, match="model"):
            create_router(chain)
