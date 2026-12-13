"""
Qdrant Client Wrapper for RAG & CAG

A lightweight wrapper around the Qdrant client designed for 
Retrieval-Augmented Generation (RAG) and Cache-Augmented Generation (CAG).

Responsibilities:
- Connect to Qdrant Cloud or a local Qdrant instance
- Create collections with the correct embedding dimensions
- Upsert document chunks with metadata
- Perform cosine similarity searches
- Automatically ingest the knowledge base if the collection is missing or empty

Collections:
- customer_support_agent → Persistent RAG knowledge-base (document chunks)
- cag_cache → Semantic cache for CAG (query → answer mapping with TTL)

Note: Long-term memory (facts and episodes) continues to be stored 
in Supabase using pgvector.
"""
import os
import sys
import uuid

from loguru import logger
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.config_utils import get_env, get_rag_config

QDRANT_URL = get_env("QDRANT_URL") or get_env("QDRANT_CLUSTER_ENDPOINT")
QDRANT_API_KEY = get_env("QDRANT_API_KEY")
RAG_CONFIG = get_rag_config()
RAG_SETTINGS = RAG_CONFIG["rag"]
VECTOR_STORE_SETTINGS = RAG_SETTINGS.get("vector_store", {})
QDRANT_COLLECTION_NAME = get_env("QDRANT_COLLECTION_NAME") or VECTOR_STORE_SETTINGS.get(
    "collection_name"
)
VECTOR_SIZE = RAG_SETTINGS["embedding"]["dimensions"]
BATCH_SIZE = RAG_SETTINGS["embedding"]["batch_size"]
TOP_K = RAG_SETTINGS["retrieval"]["top_k"]
THRESHOLD = RAG_SETTINGS["retrieval"]["score_threshold"]


_qdrant_client: Optional[QdrantClient] = None


def get_qdrant_client() -> QdrantClient:
    """
    Connect Qdrant client cloud
    requirement:
        - QDRANT URL
        - QDRANT API KEY
    """
    global _qdrant_client

    if _qdrant_client is not None:
        return _qdrant_client

    if QDRANT_URL:
        if not QDRANT_API_KEY:
            raise RuntimeError(
                "QDRANT_API_KEY is not set. Add it to your .env file."
            )
        _qdrant_client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=30,
        )
        logger.info("Connected to Qdrant Cloud at {}", QDRANT_URL)
    else:
        persist_directory = VECTOR_STORE_SETTINGS.get("persist_directory")
        if not isinstance(persist_directory, str) or not persist_directory:
            raise RuntimeError(
                "Set QDRANT_URL and QDRANT_API_KEY or configure "
                "rag.vector_store.persist_directory."
            )
        if not os.path.isabs(persist_directory):
            persist_directory = os.path.join(PROJECT_ROOT, persist_directory)
        os.makedirs(persist_directory, exist_ok=True)
        _qdrant_client = QdrantClient(path=persist_directory)
        logger.info("Connected to local Qdrant storage at {}", persist_directory)

    return _qdrant_client


def ensure_collection(
                        collection_name: str = QDRANT_COLLECTION_NAME,
                        vector_size: int = VECTOR_SIZE,
                        distance: Distance = Distance.COSINE,
                        on_disk: bool = True,
                        ) -> None:
    """
    Create collection if not exis the collection need to create
    """
    client = get_qdrant_client()

    # Get existing collection names
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        logger.info("Collection '{}' already exists — skipping creation.", collection_name)
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=distance,
            on_disk=on_disk
        ),
    )

    logger.info(
                "Created Qdrant collection '{}' (dim={}, distance={})",
                collection_name,
                vector_size,
                distance.name,
                )

def collection_info(collection_name = QDRANT_COLLECTION_NAME):
    """
    Return collection status
    """
    client = get_qdrant_client()

    info = client.get_collection(collection_name)
    return {
        "name": collection_name,
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "vector_size": info.config.params.vectors.size,  
        "distance": info.config.params.vectors.distance.name,
        "status": info.status.name,
    }

def upsert_chunks(
                    chunks: List[Dict[str, Any]], 
                    embeddings: List[List[float]], 
                    collection_name: str = QDRANT_COLLECTION_NAME, 
                    batch_size: int = BATCH_SIZE) -> int:
    """
    Upsert document chunks and their embeddings into Qdrant.

    Each chunk should contain:
        - text: The actual content
        - url: Source URL
        - title: Document title
        - strategy: Chunking method used
        - chunk_index: Position in the original document

    Extra fields are stored as metadata.

    Args:
        chunks: List of chunk dictionaries
        embeddings: Matching list of embedding vectors
        collection_name: Target Qdrant collection
        batch_size: Number of points per upsert batch

    Returns:
        Number of points successfully upserted
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings"
        )

    client = get_qdrant_client()
    total = 0

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_embeds = embeddings[i : i + batch_size]

        points = []
        for chunk, vec in zip(batch_chunks, batch_embeds):
            point_id = str(uuid.uuid4())
            payload = {
                "chunk_text": chunk.get("text", ""),
                "url": chunk.get("url", ""),
                "title": chunk.get("title", ""),
                "strategy": chunk.get("strategy", "unknown"),
                "chunk_index": chunk.get("chunk_index", 0),
            }
            # Include any extra metadata
            for k, v in chunk.items():
                if k not in ("text", "url", "title", "strategy", "chunk_index"):
                    payload[k] = v

            points.append(PointStruct(id=point_id, vector=vec, payload=payload))

        client.upsert(collection_name=collection_name, points=points)
        total += len(points)
        logger.debug("Upserted batch {}-{} ({} points)", i, i + len(points), len(points))

    logger.info("Upserted {} points into '{}'", total, collection_name)
    return total

def search_chunk(
                query_vector: List[float],
                top_k: int = TOP_K,
                score_threshold: float = THRESHOLD,
                collection_name: str = QDRANT_COLLECTION_NAME,
                strategy_filter: Optional[str] = None
                ) -> List[Dict[str, Any]]:
    """
    Semantic search over the RAG knowledge base.

    Args:
        query_vector: The embedded query vector.
        top_k: Number of results to return.
        score_threshold: Minimum similarity score (0 to 1).
        collection_name: Collection to search in.
        strategy_filter: Optional filter by chunking strategy.

    Returns:
        List of matching chunks with:
        - chunk_text
        - url
        - title
        - strategy
        - chunk_index
        - score
    """
    client = get_qdrant_client()

    query_filter = None
    if strategy_filter:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="strategy",
                    match=MatchValue(value=strategy_filter),
                )
            ]
        )

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        score_threshold=score_threshold,
    )

    results = []
    for hit in response.points:
        payload = hit.payload or {}
        result = {
            "chunk_text": payload.get("chunk_text", ""),
            "url": payload.get("url", ""),
            "title": payload.get("title", ""),
            "strategy": payload.get("strategy", "unknown"),
            "chunk_index": payload.get("chunk_index", 0),
            "score": hit.score,
        }
        # Parent-child: include parent text for richer LLM context
        if "parent_text" in payload:
            result["parent_text"] = payload["parent_text"]
        if "parent_id" in payload:
            result["parent_id"] = payload["parent_id"]
        results.append(result)

    return results    


def count_points(collection_name: str = QDRANT_COLLECTION_NAME) -> int:
    """Return the number of points in the collection."""
    client = get_qdrant_client()
    info = client.get_collection(collection_name)
    return info.points_count or 0


def collection_exists(collection_name: str = QDRANT_COLLECTION_NAME) -> bool:
    """Check whether collection_name exists in Qdrant."""
    client = get_qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    return collection_name in existing


def ensure_kb_ingested(
                        collection_name: str = QDRANT_COLLECTION_NAME,
                        source: str = "kb",
                        strategy: str = "parent_child",
                        ) -> None:
    """
    Check if the Qdrant collection has data; if not, run the ingestion pipeline.

    Called automatically by ``build_agent()`` so the agent always has a
    populated knowledge base without manual ``scripts/ingest_to_qdrant.py``
    invocations.

    Args:
        collection_name: Qdrant collection to check.
        source: Document source for ingestion (``kb``, ``markdown``, ``jsonl``).
        strategy: Chunking strategy (``parent_child``, ``fixed``, etc.).
    """
    try:
        if collection_exists(collection_name):
            n = count_points(collection_name)
            if n > 0:
                logger.info(
                    "✓ Qdrant KB ready — collection '{}' has {} points, skipping ingestion",
                    collection_name,
                    n,
                )
                return
            logger.info(
                "Collection '{}' exists but is empty — ingesting...",
                collection_name,
            )
        else:
            logger.info(
                "Collection '{}' not found — running KB ingestion...",
                collection_name,
            )

        from services.ingest_service.pipeline import run_ingest

        n = run_ingest(source=source, strategy=strategy, recreate=False)
        logger.success("✓ KB auto-ingested: {} points into '{}'", n, collection_name)

    except Exception as exc:
        logger.warning(
            "KB auto-ingest failed (RAG will work without cache warm-up): {}", exc
        )
