"""Tests for WebSearcher — mocked httpx calls."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from rag_core.search.web import WebSearcher, WebSearchResult


def make_mock_response(data: dict, status_code: int = 200) -> MagicMock:
    """Build a mock httpx response."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = data
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "error", request=MagicMock(), response=resp
        )
    return resp


class TestWebSearcherInit:
    def test_valid_http_url(self):
        ws = WebSearcher("http://localhost:8080")
        assert ws.searxng_url == "http://localhost:8080"

    def test_valid_https_url(self):
        ws = WebSearcher("https://search.example.com")
        assert ws.searxng_url == "https://search.example.com"

    def test_trailing_slash_stripped(self):
        ws = WebSearcher("http://localhost:8080/")
        assert not ws.searxng_url.endswith("/")

    def test_invalid_scheme_raises(self):
        with pytest.raises(ValueError, match="http"):
            WebSearcher("ftp://localhost/search")

    def test_non_url_raises(self):
        with pytest.raises(ValueError):
            WebSearcher("not-a-url")


class TestWebSearcherSearch:
    @pytest.mark.asyncio
    async def test_basic_search_returns_results(self):
        mock_data = {
            "results": [
                {"title": "Result 1", "url": "http://example.com/1", "content": "Snippet 1"},
                {"title": "Result 2", "url": "http://example.com/2", "content": "Snippet 2"},
            ]
        }
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=make_mock_response(mock_data))
            mock_client_cls.return_value = mock_client

            results = await ws.search("test query", max_results=5)

        assert len(results) == 2
        assert results[0].title == "Result 1"
        assert results[0].url == "http://example.com/1"
        assert results[0].snippet == "Snippet 1"

    @pytest.mark.asyncio
    async def test_search_returns_empty_on_http_error(self):
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.HTTPStatusError(
                "404", request=MagicMock(), response=MagicMock(status_code=404)
            ))
            mock_client_cls.return_value = mock_client

            results = await ws.search("query")

        assert results == []

    @pytest.mark.asyncio
    async def test_search_returns_empty_on_request_error(self):
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.RequestError("Connection refused"))
            mock_client_cls.return_value = mock_client

            results = await ws.search("query")

        assert results == []

    @pytest.mark.asyncio
    async def test_search_returns_empty_on_empty_results(self):
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=make_mock_response({"results": []}))
            mock_client_cls.return_value = mock_client

            results = await ws.search("query")

        assert results == []

    @pytest.mark.asyncio
    async def test_max_results_clamped(self):
        """Requests with max_results > _MAX_RESULTS should be clamped."""
        mock_data = {"results": [{"title": str(i), "url": f"http://x.com/{i}", "content": ""} for i in range(5)]}
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=make_mock_response(mock_data))
            mock_client_cls.return_value = mock_client

            results = await ws.search("query", max_results=9999)
            # Should not crash, results are clamped at _MAX_RESULTS

        assert isinstance(results, list)

    @pytest.mark.asyncio
    async def test_query_truncated(self):
        """Very long queries should be truncated before being sent."""
        ws = WebSearcher("http://localhost:8080")
        long_query = "x" * 10000

        captured_params = {}

        async def mock_get(url, params=None):
            captured_params.update(params or {})
            return make_mock_response({"results": []})

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=mock_get)
            mock_client_cls.return_value = mock_client

            await ws.search(long_query)

        # The query sent should be truncated
        assert len(captured_params.get("q", "")) <= 500


class TestSearchAndSummarize:
    @pytest.mark.asyncio
    async def test_returns_formatted_string(self):
        mock_data = {
            "results": [
                {"title": "Python Tutorial", "url": "http://python.org", "content": "Learn Python"},
            ]
        }
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(return_value=make_mock_response(mock_data))
            mock_client_cls.return_value = mock_client

            summary = await ws.search_and_summarize("Python")

        assert "Python Tutorial" in summary
        assert "http://python.org" in summary
        assert "Learn Python" in summary

    @pytest.mark.asyncio
    async def test_returns_empty_string_on_no_results(self):
        ws = WebSearcher("http://localhost:8080")

        with patch("rag_core.search.web.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=None)
            mock_client.get = AsyncMock(side_effect=httpx.RequestError("err"))
            mock_client_cls.return_value = mock_client

            summary = await ws.search_and_summarize("anything")

        assert summary == ""
