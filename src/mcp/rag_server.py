"""
Expose e-commerce support knowledge search through a FastMCP server.

The search tool uses the project's CAG/CRAG pipeline and Qdrant knowledge
base for stable product guides, FAQs, and store policies. Live prices,
inventory, customer, and order information must come from CRM tools.

Run from the repository root with ``python -m src.mcp.rag_server``.
"""

from typing import Any

from loguru import logger
from mcp.server.fastmcp import FastMCP

from src.agents.tools.rag_tool import RAGTool
from src.infrastructure.llm.llm_provider import chat_llm
from src.services.ingest_service.embedder import get_embedder
from src.utils.config_utils import get_rag_config


_EMBEDDING_CONFIG = get_rag_config()["rag"]["embedding"]

mcp = FastMCP("ecommerce-support-rag")
_rag: RAGTool | None = None


def _get_rag() -> RAGTool:
    """
    Create and return the configured e-commerce RAG tool.

    Returns:
        The initialized CAG/CRAG and Qdrant knowledge-base tool.
    """
    global _rag
    if _rag is None:
        logger.info("Initializing the e-commerce RAG tool for MCP.")
        embedder_options: dict[str, Any] = {
            "provider": _EMBEDDING_CONFIG["provider"],
            "model": _EMBEDDING_CONFIG.get("model"),
            "dimensions": _EMBEDDING_CONFIG.get("dimensions"),
        }
        if _EMBEDDING_CONFIG.get("device") is not None:
            embedder_options["device"] = _EMBEDDING_CONFIG["device"]

        _rag = RAGTool(
            embedder=get_embedder(**embedder_options),
            llm=chat_llm(temperature=0),
        )
    return _rag


@mcp.tool()
def search(
    query: str,
    top_k: int | None = None,
    threshold: float | None = None,
    use_cache: bool = True,
    ) -> str:
    """
    Search the internal e-commerce support knowledge base.

    Use for stable product guides, FAQs, shipping/return policies, and
    support procedures. Use CRM tools for live prices, stock, orders, or
    customer-specific information.

    Args:
        query: Customer question or support topic.
        top_k: Optional maximum number of knowledge chunks to retrieve.
        threshold: Optional minimum similarity score for direct retrieval.
        use_cache: Whether to check and populate the semantic answer cache.

    Returns:
        A generated answer or matching knowledge-base passages.
    """
    params: dict[str, Any] = {"query": query, "use_cache": use_cache}
    if top_k is not None:
        params["top_k"] = top_k
    if threshold is not None:
        params["threshold"] = threshold
    return _get_rag().dispatch("search", params)


@mcp.tool()
def cache_stats() -> str:
    """Return statistics for the semantic support-answer cache.

    Returns:
        Cache entry count, backend, collection, and availability details.
    """
    return _get_rag().dispatch("cache_stats", {})


@mcp.tool()
def clear_cache() -> str:
    """Clear the semantic cache after a support knowledge-base update.

    This maintenance action removes all cached answers; do not use it as
    part of normal customer support.

    Returns:
        Confirmation that the cache is empty.

    Raises:
        RuntimeError: If the cache is unavailable or clearing fails.
    """
    rag_tool = _get_rag()
    if not rag_tool.cache_stats()["available"]:
        raise RuntimeError("The support-answer cache is unavailable.")
    rag_tool.clear_cache()
    stats = rag_tool.cache_stats()
    if not stats["available"] or stats["total_cached"] != 0:
        raise RuntimeError("The support-answer cache could not be cleared and verified.")
    return "Support-answer cache cleared."


if __name__ == "__main__":
    logger.info("Starting the e-commerce support RAG MCP server over stdio.")
    mcp.run()
