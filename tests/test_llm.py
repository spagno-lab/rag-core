"""Tests for LLM providers and router."""

import pytest

from rag_core.llm.base import LLMProvider
from rag_core.llm.router import AllProvidersFailedError, LLMRouter
from rag_core.llm.factory import create_client


class FakeProvider(LLMProvider):
    """Test provider that returns a fixed response or raises."""

    def __init__(self, name: str, response: str = "ok", fail: bool = False):
        self._name = name
        self._response = response
        self._fail = fail

    @property
    def name(self) -> str:
        return self._name

    async def chat(self, messages, system=None):
        if self._fail:
            raise RuntimeError(f"{self._name} failed")
        return self._response

    async def stream(self, messages, system=None):
        if self._fail:
            raise RuntimeError(f"{self._name} stream failed")
        yield self._response


class TestLLMRouter:
    @pytest.mark.asyncio
    async def test_first_provider_succeeds(self):
        router = LLMRouter([FakeProvider("a", "hello"), FakeProvider("b", "world")])
        result = await router.chat([{"role": "user", "content": "test"}])
        assert result == "hello"

    @pytest.mark.asyncio
    async def test_failover(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", "fallback"),
        ])
        result = await router.chat([{"role": "user", "content": "test"}])
        assert result == "fallback"

    @pytest.mark.asyncio
    async def test_all_fail(self):
        router = LLMRouter([
            FakeProvider("a", fail=True),
            FakeProvider("b", fail=True),
        ])
        with pytest.raises(AllProvidersFailedError):
            await router.chat([{"role": "user", "content": "test"}])

    def test_empty_chain(self):
        with pytest.raises(ValueError):
            LLMRouter([])

    def test_name(self):
        router = LLMRouter([FakeProvider("a"), FakeProvider("b")])
        assert "a" in router.name
        assert "b" in router.name


class TestFactory:
    def test_create_llama_cpp(self):
        client = create_client("llama_cpp", "test-model", "http://localhost:8080")
        assert "llama_cpp" in client.name

    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown"):
            create_client("nonexistent", "model")
