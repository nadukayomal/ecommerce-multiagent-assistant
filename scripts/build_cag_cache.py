"""
Rebuild the semantic CAG cache from the project's configured FAQ Markdown files.

The script loads configured FAQs, initializes the same embedding model used by
RAG, creates the CAG/CRAG-backed RAG tool, and checks that its Qdrant cache is
available. It then clears the old entries, stores each explicit FAQ
question/answer pair, verifies that entries were persisted, and searches for
the first question as a smoke test. Run from the repository root with
``python scripts/build_cag_cache.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.agents.tools.rag_tool import RAGTool
from src.infrastructure.llm.llm_provider import chat_llm
from src.services.ingest_service.embedder import get_embedder
from src.utils.config_utils import get_env, get_rag_config
from src.utils.rag_utils import load_faqs

CONFIG = get_rag_config()
RAG_CONFIG = CONFIG["rag"]
CAG_CONFIG = CONFIG["cag"]


def rebuild_cag_cache() -> None:
    """
    Clear the existing CAG cache and repopulate it from configured FAQs.

    Args:
        None.

    Returns:
        None.

    Raises:
        RuntimeError: If chat generation or the CAG cache is unavailable, or
            if the cache cannot be populated and verified.
    """
    logger.info("Loading FAQ questions and answers...")
    faqs = load_faqs()
    logger.info("Loaded {} explicit FAQ pairs.", len(faqs))
    if not faqs:
        raise RuntimeError(
            "No FAQs loaded. Check the configured data.faq directory and FAQ format."
        )

    logger.info("Initializing the configured chat model and embeddings...")
    if not get_env("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is required to initialize the CRAG service")

    llm = chat_llm(max_tokens=RAG_CONFIG["generation"]["max_output_tokens"])
    if llm is None:
        raise RuntimeError("Unable to initialize the configured chat model")

    embedding_config = RAG_CONFIG["embedding"]
    # Keep cache vectors compatible with the collection and the RAG knowledge
    # base: Qdrant vectors from different models or dimensions cannot be mixed.
    if embedding_config["model"] != CAG_CONFIG["embedding_model"]:
        raise ValueError(
            "RAG and CAG embedding models must match before rebuilding the cache"
        )
    if embedding_config["dimensions"] != CAG_CONFIG["vector_size"]:
        raise ValueError(
            "RAG embedding dimensions must match the configured CAG vector size"
        )

    embedder_options = {
        "provider": embedding_config["provider"],
        "model": embedding_config["model"],
        "dimensions": embedding_config["dimensions"],
    }
    if embedding_config.get("device") is not None:
        embedder_options["device"] = embedding_config["device"]
    embedder = get_embedder(**embedder_options)

    rag_tool = RAGTool(embedder=embedder, llm=llm)

    # Do not destroy the existing cache unless Qdrant initialization succeeded.
    initial_stats = rag_tool.cache_stats()
    if not initial_stats.get("available"):
        raise RuntimeError("CAG cache is unavailable; refusing to clear existing entries")

    logger.info("Clearing the existing CAG cache...")
    rag_tool.clear_cache()
    if rag_tool.cache_stats().get("total_cached", 0) != 0:
        raise RuntimeError("CAG cache was not empty after clear_cache()")

    logger.info("Writing FAQ pairs into the CAG cache...")
    warmed_count = rag_tool.warm_cache(faqs)
    final_stats = rag_tool.cache_stats()
    total_cached = final_stats.get("total_cached", 0)
    if not final_stats.get("available") or total_cached == 0:
        raise RuntimeError("FAQ cache entries were not persisted to Qdrant")

    logger.success(
        "Processed {} FAQ pairs; the CAG collection now contains {} entries.",
        warmed_count,
        total_cached,
    )

    logger.info("Testing the cache with a known FAQ query...")
    test_query = faqs[0]["query"]
    result = rag_tool.search(test_query)
    if not result:
        raise RuntimeError("Cache smoke test returned an empty answer")
    logger.info("Test query: {}", test_query)
    logger.info("Cached answer: {}", result)


if __name__ == "__main__":
    rebuild_cag_cache()
