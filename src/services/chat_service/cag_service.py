"""
Coordinate cache-augmented and corrective RAG answer generation.

The service checks a semantic cache before running CRAG. A cache hit returns
quickly. A cache miss runs CRAG and stores only an answer that meets the
configured confidence threshold.
"""
import time
import re as _re
from loguru import logger
from typing import Any, Dict, List

from src.services.chat_service.cag_cache import CAGCache
from src.services.chat_service.crag_service import CRAGService
from src.utils.config_utils import get_rag_config

CAG_CONFIG = get_rag_config()["cag"]
CRAG_CONFIG = get_rag_config()["crag"]

CAG_COLLECTION_NAME = CAG_CONFIG["collection_name"]
CAG_EMBEDDING_MODEL = CAG_CONFIG["embedding_model"]
CAG_VECTOR_SIZE = CAG_CONFIG["vector_size"]
CAG_DISTANCE_METRIC = CAG_CONFIG["distance_metric"]
CAG_SIMILARITY_THRESHOLD = CAG_CONFIG["similarity_threshold"]
CAG_CACHE_TTL = CAG_CONFIG["cache_ttl"]
CAG_MAX_CACHE_SIZE = CAG_CONFIG["max_cache_size"]

CRAG_CONFIDENCE_THRESHOLD = CRAG_CONFIG["crag_confidence_threshold"]
CRAG_EXPANDED_K = CRAG_CONFIG["crag_expanded_k"]
CRAG_TOP_K_RESULTS = CRAG_CONFIG["top_k_results"]


class CAGService:
    """Combine semantic caching with corrective RAG retrieval."""

    def __init__(self, crag_service: CRAGService, cache: CAGCache):
        """
        Initialize the CAG and CRAG pipeline.

        Args:
            crag_service: CRAG service used after a cache miss.
            cache: Semantic cache used for query lookups and writes.

        Returns:
            None.
        """
        self.crag_service = crag_service
        self.cache = cache

    def generate(self, user_query: str, use_cache: bool = True) -> Dict[str, Any]:
        """
        Generate an answer with cache-first retrieval.

        Args:
            user_query: The question to answer.
            use_cache: Whether to check and update the semantic cache.

        Returns:
            Answer data including cache hit status and CRAG confidence values.
        """
        start = time.time()

        if use_cache:
            # KNN-1 cache lookup: CAGCache embeds the query and compares it
            # against cached embeddings using the configured similarity threshold.
            cached = self.cache.get(user_query)
            if cached:
                latency_ms = int((time.time() - start) * 1000)
                logger.info(
                    "CAG cache HIT (score={:.3f}) for: {}",
                    cached.get("score", 0),
                    user_query[:60],
                )
                return {
                    "answer": cached["answer"],
                    "evidence_urls": cached.get("evidence_urls", []),
                    "cache_hit": True,
                    "cache_score": cached.get("score", 0),
                    "generation_time": 0.0,
                    "cache_latency_ms": latency_ms,
                }

        # Cache miss: use CRAG to retrieve evidence and generate a fresh answer.
        crag_result = self.crag_service.generate(user_query)
        answer = crag_result.get("answer", "")
        evidence_urls = crag_result.get("evidence_urls", [])

        result: Dict[str, Any] = {
            "answer": answer,
            "evidence_urls": evidence_urls,
            "cache_hit": False,
            "confidence_initial": crag_result.get("confidence_initial", 0),
            "confidence_final": crag_result.get("confidence_final", 0),
            "correction_applied": crag_result.get("correction_applied", False),
            "generation_time": crag_result.get("generation_time", 0),
            "num_docs": crag_result.get("docs_used", 0),
        }

        # Cache only confident answers. Low-confidence or uncertain answers
        # should not become persistent defaults for future semantically
        # similar questions.
        _confident = result.get("confidence_final", 0) >= CRAG_CONFIDENCE_THRESHOLD

        if use_cache and answer and _confident:
            # Remove a repeated conversational greeting so the cached answer
            # remains focused on the user's actual question.
            _greet_re = _re.compile(
                r"^\s*(?:hello|hi|hey|good\s+(?:morning|afternoon|evening))"
                r"[ ,\-]+[A-Z][a-zA-Z']*[ ,\-]*\n?",
                _re.IGNORECASE,
            )
            cached_answer = _greet_re.sub("", answer, count=1).lstrip()
            self.cache.set(user_query, {"answer": cached_answer, "evidence_urls": evidence_urls})
            logger.info("CAG cache MISS -> cached for: {}", user_query[:60])

        elif use_cache and answer:
            logger.debug(
                "CAG cache: not caching low-confidence answer (conf={:.2f}) for: {}",
                result.get("confidence_final", 0), user_query[:60],
            )

        latency_ms = int((time.time() - start) * 1000)

        return result

    def warm_cache(self, queries: List[Any]) -> int:
        """
        Preload or regenerate a collection of cache entries.

        Args:
            queries: Strings to answer through CRAG, or dictionaries containing
                ``query`` and ``answer`` values for direct cache insertion.

        Returns:
            Number of cache entries added or generated.
        """
        cached_count = 0
        for item in queries:
            if isinstance(item, dict) and "query" in item and "answer" in item:
                query = item["query"]
                if not self.cache.get(query):
                    self.cache.set(query, {"answer": item["answer"], "evidence_urls": []})
                    cached_count += 1
            elif isinstance(item, str):
                query = item
                if not self.cache.get(query):
                    self.generate(query, use_cache=True)
                    cached_count += 1
        return cached_count

    def cache_stats(self) -> Dict[str, Any]:
        """
        Return summary information about the semantic cache.

        Args:
            None.

        Returns:
            A dictionary containing cache entry and configuration statistics.
        """
        return self.cache.stats()

    def clear_cache(self) -> None:
        """
        Remove all entries and recreate the CAG cache collection.

        Args:
            None.

        Returns:
            None.
        """
        self.cache.clear()