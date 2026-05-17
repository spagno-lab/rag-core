"""Web search via SearXNG for up-to-date information."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

logger = logging.getLogger(__name__)


@dataclass
class WebSearchResult:
    """A single web search result."""

    title: str
    url: str
    snippet: str


class WebSearcher:
    """Search the web via a SearXNG instance."""

    def __init__(
        self,
        searxng_url: str = "http://172.17.0.1:8080",
        language: str = "en",
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/")
        self.language = language

    async def search(self, query: str, max_results: int = 5) -> list[WebSearchResult]:
        """Query SearXNG and return parsed results."""
        params = {
            "q": query,
            "format": "json",
            "language": self.language,
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{self.searxng_url}/search", params=params)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            logger.error("SearXNG HTTP error %s: %s", exc.response.status_code, exc)
            return []
        except httpx.RequestError as exc:
            logger.error("SearXNG request failed: %s", exc)
            return []
        except Exception:
            logger.exception("Unexpected error querying SearXNG")
            return []

        results: list[WebSearchResult] = []
        for item in data.get("results", [])[:max_results]:
            results.append(
                WebSearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                )
            )
        logger.info("Web search for '%s' returned %d results", query[:60], len(results))
        return results

    async def search_and_summarize(self, query: str, max_results: int = 5) -> str:
        """Search and format results as context text for the LLM."""
        results = await self.search(query, max_results)
        if not results:
            return ""
        lines: list[str] = []
        for i, r in enumerate(results, 1):
            lines.append(f"[{i}] {r.title}")
            lines.append(f"    URL: {r.url}")
            if r.snippet:
                lines.append(f"    {r.snippet}")
            lines.append("")
        return "\n".join(lines).strip()
