"""Run a RAG query from the command line without starting FastAPI.

Run with ``python -m src.api.routers.chat "your question"`` from the project
root. Without a question, the saved sample query is used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from loguru import logger

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.infrastructure.db.qdrant_client import collection_exists, count_points
from src.infrastructure.llm.llm_provider import chat_llm
from src.services.chat_service.rag_service import RAGService
from src.services.ingest_service.embedder import get_embedder
from src.services.ingest_service.pipeline import run_ingest
from src.utils.config_utils import get_env, get_rag_config

# user_query = "What is the last day I can return this item?"
# user_query = "How can I reach a customer support representative?"
user_query = "What is the Capital of USA"
RAG_SETTINGS = get_rag_config()["rag"]


def build_rag_service() -> RAGService:
    """Create the RAG service using configured embedding and chat providers.

    Args:
        None.

    Returns:
        A configured RAG service ready to answer questions.
    """
    embedding_config = RAG_SETTINGS["embedding"]
    embedder_options: dict[str, Any] = {
        "provider": embedding_config["provider"],
        "model": embedding_config.get("model"),
        "dimensions": embedding_config.get("dimensions"),
    }
    if embedding_config.get("device") is not None:
        embedder_options["device"] = embedding_config["device"]
    embedder = get_embedder(**embedder_options)

    if not get_env("OPENROUTER_API_KEY"):
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for chat generation. "
            "Set it in the project .env file."
        )
    llm = chat_llm(
        max_tokens=RAG_SETTINGS["generation"]["max_output_tokens"]
    )
    if llm is None:
        raise RuntimeError("Unable to initialize the configured chat model")

    retrieval_config = RAG_SETTINGS["retrieval"]
    return RAGService(
        embedder=embedder,
        llm=llm,
        k=retrieval_config["top_k"],
        score_threshold=retrieval_config["score_threshold"],
    )


def ensure_knowledge_base() -> None:
    """Ingest configured source files if the Qdrant collection is empty.

    Args:
        None.

    Returns:
        None. Existing collections with points are left unchanged.
    """
    collection_name = RAG_SETTINGS["vector_store"]["collection_name"]
    if collection_exists(collection_name) and count_points(collection_name) > 0:
        logger.info("Using existing Qdrant collection '{}'", collection_name)
        return

    logger.info("Qdrant collection '{}' is missing or empty; ingesting sources", collection_name)
    run_ingest()


def run_rag_query(query: str) -> dict[str, Any]:
    """Run one user question through retrieval and answer generation.

    Args:
        query: Question to answer using the configured RAG pipeline.

    Returns:
        A result containing the answer, retrieved evidence, source URLs,
        generation time, and number of documents.
    """
    if not query.strip():
        raise ValueError("The query must not be empty")

    ensure_knowledge_base()
    service = build_rag_service()
    return service.generate(query.strip())


def main() -> None:
    """Read a query argument and print the RAG answer and source URLs.

    Args:
        None.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser(description="Ask a question using the RAG pipeline.")
    parser.add_argument(
        "query",
        nargs="?",
        default=user_query,
        help="Question to ask; defaults to the saved sample question.",
    )
    args = parser.parse_args()

    result = run_rag_query(args.query)
    print(result["answer"])
    if result["evidence_urls"]:
        print("\nSources:")
        for source_url in result["evidence_urls"]:
            print(f"- {source_url}")
    print(f"\nRetrieved documents: {result['num_docs']}")
    print(f"Generation time: {result['generation_time']:.2f}s")


if __name__ == "__main__":
    main()
