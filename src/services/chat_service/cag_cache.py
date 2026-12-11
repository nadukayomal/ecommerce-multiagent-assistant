"""CAG cache settings loaded from the project RAG YAML configuration."""

import json
import time
import uuid

from typing import Any, Dict, List, Optional
from loguru import logger
from qdrant_client.http.models import Distance, VectorParams
from qdrant_client.http.models import PointStruct
from src.utils.config_utils import get_rag_config
from src.infrastructure.db.qdrant_client import get_qdrant_client, collection_exists

CAG_CONFIG = get_rag_config()["cag"]
CAG_COLLECTION_NAME: str = CAG_CONFIG["collection_name"]
CAG_EMBEDDING_MODEL: str = CAG_CONFIG["embedding_model"]
CAG_VECTOR_SIZE: int = CAG_CONFIG["vector_size"]
CAG_DISTANCE_METRIC: str = CAG_CONFIG["distance_metric"]
CAG_SIMILARITY_THRESHOLD: float = CAG_CONFIG["similarity_threshold"]
CAG_CACHE_TTL: int = CAG_CONFIG["cache_ttl"]
CAG_MAX_CACHE_SIZE: int = CAG_CONFIG["max_cache_size"]



class CAGCache:
    def __init__(
                self, 
                embedder: Any, 
                collection_name: Optional[str] = CAG_COLLECTION_NAME,
                dim: Optional[int] = CAG_VECTOR_SIZE,
                similarity_threshold: Optional[float] = CAG_SIMILARITY_THRESHOLD,
                ttl_secords: Optional[int] = CAG_CACHE_TTL) -> None:
        """
        Initialize the semantic CAG cache.

        Args:
            embedder: Embedding provider used to convert queries into vectors.
            collection_name: Name of the Qdrant collection for cached entries.
            dim: Number of values in each query embedding vector.
            similarity_threshold: Minimum similarity score for a cache match.
            ttl_secords: Lifetime of a cache entry in seconds.

        Returns:
            None.
        """
        self.embedder = embedder
        self.collection_name = collection_name
        self.dim = dim
        self.similarity_threshold = similarity_threshold
        self.ttl_secords = ttl_secords
        self.ttl_seconds = ttl_secords

        # Ensure the Qdrant collection exists
        self._available = False

        try:
            self._client = get_qdrant_client()
            if not collection_exists(self.collection_name):
                self._create_collection()
            self._available = True
            logger.info(
                "CAG cache ready (Qdrant collection='{}', dim={}, threshold={:.2f})",
                self.collection_name,
                self.dim,
                self.similarity_threshold,
            )

        except Exception as exc:
            logger.warning(
                "CAG cache DISABLED — Qdrant unavailable: {}. "
                "All lookups will miss; every query runs full RAG.",
                exc,
            )

    def _create_collection(self):
        """
        Create the Qdrant collection used by the CAG cache.

        Args:
            None.

        Returns:
            None.
        """
        self._client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.dim,
                distance=Distance.COSINE,
                on_disk=False
            ),
        )

        logger.info(
            "Created CAG cache collection '{}' (dim={}, COSINE)",
            self.collection_name,
            self.dim,
        )

    def get(self, user_query: str) -> Optional[Dict[str, Any]]:
        """
        Find a cached response for a similar user query.

        Args:
            user_query: The user's question to search for in the cache.

        Returns:
            A dictionary containing the cached query, answer, evidence URLs,
            timestamp, and similarity score. Returns None when no valid match
            is found.
        """
        if not self._available:
            return None

        # Embedded user query
        try:
            query_vec = self.embedder.embed_query(user_query)
        except Exception as exc:
            logger.warning("CAG embed failed: {}", exc)
            return None

        # KNN-1 Search
        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                limit=1,
                score_threshold=self.similarity_threshold,
            )
        except Exception as exc:
            logger.warning("CAG cache GET error: {}", exc)
            return None

        if not response.points:
            return None

        hit = response.points[0]
        similarity = hit.score
        payload = hit.payload or {}

        # TTL filtering: skip entries older than ttl_seconds
        if self.ttl_seconds and self.ttl_seconds > 0:
            entry_ts = payload.get("ts", 0)
            if entry_ts and (time.time() - float(entry_ts)) > self.ttl_seconds:
                logger.debug("CAG cache expired: '{}' → deleting point {}", user_query[:50], hit.id)
                try:
                    self._client.delete(
                        collection_name=self.collection_name,
                        points_selector=[hit.id],
                    )
                except Exception as exc:
                    logger.warning("Failed to delete expired CAG entry: {}", exc)
                return None

        cached_query = payload.get("query", "")
        logger.info(
            "CAG cache HIT (sim={:.3f}): '{}' → matched '{}'",
            similarity,
            user_query[:50],
            cached_query[:50],
        )

        evidence_raw = payload.get("evidence_urls", "[]")
        try:
            evidence_urls = json.loads(evidence_raw) if isinstance(evidence_raw, str) else evidence_raw
        except (json.JSONDecodeError, TypeError):
            evidence_urls = []

        return {
            "query": cached_query,
            "answer": payload.get("answer", ""),
            "evidence_urls": evidence_urls,
            "ts": float(payload.get("ts", 0)),
            "score": similarity,
        }

    def set(self, user_query: str, response: Dict[str, Any]) -> None:
        """
        Store a question and response in the CAG cache.

        Args:
            user_query: The user's question to store.
            response: A dictionary containing the answer and evidence URLs.

        Returns:
            None.
        """
        if not self._available:
            return

        try:
            query_vec = self.embedder.embed_query(user_query)
        except Exception as exc:
            logger.warning("CAG embed failed on SET: {}", exc)
            return
        
        # First, search and destroy any existing entries for this exact same semantic query
        # This prevents the cache from filling up with duplicates over time when TTL expires
        try:
            existing = self._client.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                limit=10, # Check for a few in case duplicates already exist
                score_threshold=0.99, # practically identical queries
            )
            if existing.points:
                existing_ids = [p.id for p in existing.points]
                self._client.delete(
                    collection_name=self.collection_name,
                    points_selector=existing_ids,
                )
                logger.debug("CAG cache replaced {} existing duplicates for '{}'", len(existing_ids), user_query[:50])
        except Exception as exc:
            logger.warning("CAG cache failed to clean existing duplicates: {}", exc)

        point_id = str(uuid.uuid4())

        payload = {
            "query": user_query,
            "answer": response.get("answer", ""),
            "evidence_urls": json.dumps(response.get("evidence_urls", [])),
            "ts": time.time(),
        }

        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=[PointStruct(id=point_id, vector=query_vec, payload=payload)],
            )
            logger.debug("CAG cache SET: '{}' → point={}", user_query[:60], point_id)
        except Exception as exc:
            logger.warning("CAG cache SET error: {}", exc)

    def clear(self) -> None:
        """
        Remove all cached entries and recreate the cache collection.

        Args:
            None.

        Returns:
            None.
        """
        if not self._available:
            return

        try:
            self._client.delete_collection(self.collection_name)
            logger.info("Dropped CAG cache collection '{}'", self.collection_name)
        except Exception:
            pass 

        self._create_collection()
        logger.info("CAG cache cleared and collection recreated")

    def stats(self) -> Dict[str, Any]:
        """
        Return summary information about the CAG cache.

        Args:
            None.

        Returns:
            A dictionary with entry count, backend name, collection name,
            similarity threshold, TTL, and cache availability.
        """

        return {
            "total_cached": self._count(),
            "backend": "qdrant",
            "collection": self.collection_name,
            "similarity_threshold": self.similarity_threshold,
            "ttl_seconds": self.ttl_seconds,
            "available": self._available,
        }

    def _count(self) -> int:
        """
        Count the entries currently stored in the CAG collection.

        Args:
            None.

        Returns:
            The number of cached points, or zero if the cache is unavailable.
        """
        if not self._available:
            return 0
        try:
            info = self._client.get_collection(self.collection_name)
            return info.points_count or 0
        except Exception:
            return 0