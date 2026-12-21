"""Expose configured Tavily web search through a FastMCP server.

Use web search for relevant current public information that is not in the
store's own knowledge base. Customer records, current prices, inventory,
and order status must come from the CRM or internal knowledge tools.

Run from the repository root with ``python -m src.mcp.web_server``.
"""

from loguru import logger
from mcp.server.fastmcp import FastMCP

from src.agents.tools.web_search import WebSearchTool
from src.utils.config_utils import get_tavily_config


_TAVILY_CONFIG = get_tavily_config()

mcp = FastMCP("ecommerce-web-search")
_web: WebSearchTool | None = None


def _get_web() -> WebSearchTool:
    """Create and return the configured Tavily search tool.

    Returns:
        The initialized e-commerce web-search tool.
    """
    global _web
    if _web is None:
        logger.info("Initializing Tavily web search for the e-commerce agent.")
        _web = WebSearchTool(
            max_results=_TAVILY_CONFIG.get("max_result"),
            search_depth=_TAVILY_CONFIG.get("search_depth"),
            prefer_domains=_TAVILY_CONFIG.get("prefer_domains"),
        )
    return _web


@mcp.tool()
def web_search(query: str, max_results: int | None = None) -> str:
    """Search the public web for current information relevant to a customer.

    Use for current public announcements, carrier disruptions, or external
    product guidance not covered by the store's internal knowledge base.
    Do not use for private customer data or live store prices, inventory, or
    order details.

    Args:
        query: Current public information to search for.
        max_results: Optional result limit; defaults to the Tavily config.

    Returns:
        Tavily's summary and ranked source snippets with URLs.
    """
    if not query.strip():
        raise ValueError("The web-search query cannot be empty.")
    if max_results is not None and max_results <= 0:
        raise ValueError("max_results must be greater than zero.")
    return _get_web().dispatch(
        "search",
        {"query": query, "max_results": max_results},
    )


if __name__ == "__main__":
    logger.info("Starting the e-commerce web-search MCP server over stdio.")
    mcp.run()
