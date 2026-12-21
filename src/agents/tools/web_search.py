"""Search the web with Tavily using settings from ``config/config.yaml``."""

import os
import time

from datetime import datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from loguru import logger
from tavily import TavilyClient

from src.infrastructure.observability import observe, update_current_observation
from src.utils.config_utils import get_env, get_tavily_config

TAVILY_CONFIG = get_tavily_config()

_ALLOWED_SEARCH_DEPTHS = {"basic", "advanced", "fast", "ultra-fast"}
TIMEZONE = TAVILY_CONFIG.get("timezone")

class WebSearchTool:
    """Search with Tavily and format the returned answer and source snippets."""

    def __init__(
                self,
                max_results: Optional[int] = None,
                search_depth: Optional[str] = None,
                prefer_domains: Optional[List[str]] = None,
                ) -> None:
        """
        Set up the Tavily client and store the requested search options.

        Args:
            max_results: Maximum result count to request and display. If None,
                Tavily's default is used for the request.
            search_depth: Tavily search-depth setting, or None to use the
                client's default.
            prefer_domains: Domains stored as a preference for this tool.
                Defaults to ``.lk``, ``.gov``, and ``.org``. The current search
                method does not pass this list to Tavily.

        Returns:
            None. The client, options, and configured timezone are stored on
            the instance.

        Raises:
            RuntimeError: If ``TAVILY_API_KEY`` is not set.
        """
        api_key = get_env("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY must be configured to use web search")

        self.client = TavilyClient(api_key=api_key)
        self.max_results = max_results
        self.search_depth = search_depth
        self.prefer_domains = prefer_domains or [".lk", ".gov", ".org"]
        self.timezone = ZoneInfo(TIMEZONE)

    @observe(name="web_search")
    def search(self, query: str, max_results: Optional[int] = None) -> str:
        """
        Send a query to Tavily and format its answer and sources as text.

        Args:
            query: Question or topic to search for.
            max_results: Optional result limit for this request. A falsey value
                falls back to the instance's ``max_results`` setting.

        Returns:
            A formatted string containing Tavily's answer, result snippets,
            source URLs, and local search time. Returns a message when Tavily
            raises an error or returns no results.
        """
        start = time.time()
        update_current_observation(input=query)

        try:
            response = self.client.search(
                query=query,
                max_results=max_results or self.max_results,
                search_depth=self.search_depth,
                include_answer=True,
                include_raw_content=False,
            )
        except Exception as exc:
            logger.error("Web search failed: {}", exc)
            return f"Web search failed: {exc}"

        latency_ms = int((time.time() - start) * 1000)
        results = response.get("results", [])

        update_current_observation(
            metadata={
                "latency_ms": latency_ms,
                "result_count": len(results),
                "search_depth": self.search_depth,
            },
        )

        if not results:
            return "No web results found for your query."

        lines: List[str] = []

        answer = response.get("answer")
        if answer:
            lines.append(f"Summary: {answer}\n")

        lines.append("Web sources:")
        for idx, item in enumerate(results[: self.max_results], 1):
            title = item.get("title", "")
            content = item.get("content", "")
            url = item.get("url", "")
            snippet = content[:300] + "…" if len(content) > 300 else content
            lines.append(f"  {idx}. {title}\n     {snippet}\n     URL: {url}")

        checked_at = datetime.now(self.timezone).strftime("%Y-%m-%d %H:%M %Z")
        lines.append(f"\n(checked at {checked_at}, {latency_ms}ms)")
        return "\n".join(lines)

    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """
        Dispatch a web-search request by action name.

        Args:
            action: Name of the action to run. Only ``search`` is supported.
            params: Keyword arguments for ``search``, usually ``query`` and
                optionally ``max_results``.

        Returns:
            Formatted search output, or an unsupported-action message.
        """
        if action != "search":
            return f"Unknown web_search action: {action}"
        return self.search(**params)