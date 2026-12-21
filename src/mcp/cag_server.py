"""
Expose the e-commerce support answer cache through a FastMCP server.

The tools let an MCP client find, add, inspect, and clear stable support
answers stored in the project's Qdrant-backed CAG cache. Live customer,
order, price, and inventory information should come from CRM tools instead.
"""

from typing import Any, Dict, List

from loguru import logger
from mcp.server.fastmcp import FastMCP

from src.services.chat_service.cag_cache import CAGCache
from src.services.ingest_service.embedder import get_embedder
from src.utils.config_utils import get_rag_config


_RAG_CONFIG = get_rag_config()
_EMBEDDING_CONFIG = _RAG_CONFIG["rag"]["embedding"]
_CAG_CONFIG = _RAG_CONFIG["cag"]

mcp = FastMCP("ecommerce-cag-cache")
_cache: CAGCache | None = None


def _get_cache() -> CAGCache:
    """
    Create and return the shared configured CAG cache.

    Returns:
        The initialized Qdrant-backed semantic cache.
    """
    global _cache
    if _cache is None:
        logger.info("Initializing the e-commerce CAG cache for MCP.")
        embedder = get_embedder(
            provider=_EMBEDDING_CONFIG["provider"],
            model=_EMBEDDING_CONFIG["model"],
            dimensions=_EMBEDDING_CONFIG["dimensions"],
        )
        _cache = CAGCache(
            embedder=embedder,
            collection_name=_CAG_CONFIG["collection_name"],
            dim=_CAG_CONFIG["vector_size"],
            similarity_threshold=_CAG_CONFIG["similarity_threshold"],
            ttl_secords=_CAG_CONFIG["cache_ttl"],
        )
    return _cache


def _require_available_cache() -> CAGCache:
    """
    Return the cache or raise when its Qdrant backend is unavailable.

    Returns:
        An available CAG cache.

    Raises:
        RuntimeError: If the cache could not connect to Qdrant.
    """
    cache = _get_cache()
    if not cache.stats()["available"]:
        raise RuntimeError(
            "The CAG cache is unavailable. Check the Qdrant configuration and connection."
        )
    return cache


@mcp.tool()
def cag_get(query: str) -> Dict[str, Any]:
    """
    Look up a semantically similar cached support answer.

    Args:
        query: Customer question to search for in the semantic cache.

    Returns:
        A result with hit status, matched query, answer, evidence URLs,
        similarity score, and cache-entry timestamp.
    """
    hit = _require_available_cache().get(query)
    if hit is None:
        return {
            "hit": False,
            "query": "",
            "answer": "",
            "evidence_urls": [],
            "score": 0.0,
            "ts": 0.0,
        }
    return {
        "hit": True,
        "query": hit.get("query", ""),
        "answer": hit.get("answer", ""),
        "evidence_urls": hit.get("evidence_urls", []),
        "score": float(hit.get("score", 0.0)),
        "ts": float(hit.get("ts", 0.0)),
    }


@mcp.tool()
def cag_set(
    query: str,
    answer: str,
    evidence_urls: List[str] | None = None,
    ) -> str:
    """
    Cache a stable e-commerce support answer for similar future questions.

    Args:
        query: Customer question used as the semantic cache key.
        answer: Stable support answer to return for similar questions.
        evidence_urls: Optional source URLs supporting the answer.

    Returns:
        A confirmation that the cache entry was written and verified.

    Raises:
        RuntimeError: If the cache is unavailable or the write cannot be verified.
    """
    cache = _require_available_cache()
    cache.set(query, {"answer": answer, "evidence_urls": evidence_urls or []})
    if cache.get(query) is None:
        raise RuntimeError("The cache write could not be verified.")
    return f"Cached support answer for: '{query[:80]}'"


@mcp.tool()
def cag_stats() -> Dict[str, Any]:
    """
    Return cache availability, size, backend, and configured thresholds.

    Returns:
        CAG cache statistics including entry count and availability.
    """
    return _get_cache().stats()


@mcp.tool()
def cag_clear() -> str:
    """
    Delete all cached answers and recreate the cache collection.

    Returns:
        A confirmation after the empty cache has been verified.

    Raises:
        RuntimeError: If the cache is unavailable or could not be cleared.
    """
    cache = _require_available_cache()
    cache.clear()
    stats = cache.stats()
    if not stats["available"] or stats["total_cached"] != 0:
        raise RuntimeError("The CAG cache could not be cleared and verified.")
    return "CAG support-answer cache cleared."


if __name__ == "__main__":
    logger.info("Starting the e-commerce CAG MCP server over stdio.")
    mcp.run()
