"""
Provide the agent with knowledge-base search and cache management.

With an LLM configured, searches flow through CAG first: a semantic cache hit
returns immediately, while a miss uses CRAG to retrieve evidence and create an
answer. Without an LLM, or if the CAG/CRAG flow fails, the tool embeds the query
and returns matching Qdrant chunks directly. The remaining methods let the
agent warm, inspect, clear, or dispatch cache-related actions.
"""

from typing import Any, Dict, List, Optional, Union

from loguru import logger

from src.infrastructure.db.qdrant_client import search_chunk
from src.services.chat_service.cag_cache import CAGCache
from src.services.chat_service.cag_service import CAGService
from src.services.chat_service.crag_service import CRAGService
from src.services.chat_service.rag_service import QdrantRetriever
from src.utils.config_utils import get_rag_config

RAG_CONFIG = get_rag_config()["rag"]
RETRIEVAL_CONFIG = RAG_CONFIG["retrieval"]
CAG_CONFIG = get_rag_config()["cag"]
CRAG_CONFIG = get_rag_config()["crag"]

TOP_K_RESULTS: int = RETRIEVAL_CONFIG["top_k"]
SIMILARITY_THRESHOLD: float = RETRIEVAL_CONFIG["score_threshold"]
CRAG_INITIAL_K: int = CRAG_CONFIG["top_k_results"]
CRAG_EXPANDED_K: int = CRAG_CONFIG["crag_expanded_k"]
CRAG_CONFIDENCE_THRESHOLD: float = CRAG_CONFIG["crag_confidence_threshold"]


class RAGTool:
    """Expose CAG/CRAG answering and direct Qdrant search to an agent."""

    def __init__(self, embedder: Any, llm: Optional[Any]) -> None:
        """
        Initialize the search tool and its configured cache/retrieval services.

        Args:
            embedder: Provider used to create query embeddings.
            llm: Language model used to generate answers, or None for search-only
                mode.

        Returns:
            None.
        """
        self.embedder = embedder
        self.llm = llm
        self._cache = CAGCache(
            embedder=embedder,
            collection_name=CAG_CONFIG["collection_name"],
            dim=CAG_CONFIG["vector_size"],
            similarity_threshold=CAG_CONFIG["similarity_threshold"],
            ttl_secords=CAG_CONFIG["cache_ttl"],
        )
        self._cag_service: Optional[CAGService] = None

        if llm is not None:
            # CRAG reuses the configured Qdrant retriever and expands the
            # number of results when the initial evidence is not confident.
            retriever = QdrantRetriever(
                embedder=embedder,
                top_k=CRAG_INITIAL_K,
                score_threshold=SIMILARITY_THRESHOLD,
            )
            crag_service = CRAGService(
                retriever=retriever,
                llm=llm,
                initial_k=CRAG_INITIAL_K,
                expanded_k=CRAG_EXPANDED_K,
            )
            self._cag_service = CAGService(
                crag_service=crag_service,
                cache=self._cache,
            )
            logger.info(
                "RAGTool initialized: CAG cache -> CRAG "
                "(k={}, expanded_k={}, confidence_threshold={:.2f})",
                CRAG_INITIAL_K,
                CRAG_EXPANDED_K,
                CRAG_CONFIDENCE_THRESHOLD,
            )
        else:
            logger.info("RAGTool initialized in direct Qdrant search mode (no LLM)")

    def search(
                self,
                user_query: str,
                top_k: int = TOP_K_RESULTS,
                threshold: float = SIMILARITY_THRESHOLD,
                use_cache: bool = True,
                ) -> str:
        """
        Search the knowledge base and return an answer or matching chunks.

        Args:
            user_query: Question or topic to search for.
            top_k: Maximum number of chunks for direct Qdrant search.
            threshold: Minimum similarity score for direct search matches.
            use_cache: Whether to check and populate the semantic cache.

        Returns:
            The generated answer, formatted search results, or an explanatory
            error message.
        """
        if self._cag_service is not None:
            try:
                # The CAG service handles both the fast cache-hit path and
                # the slower CRAG retrieval/generation path.
                result = self._cag_service.generate(user_query, use_cache=use_cache)
                return result.get("answer", "") or (
                    "No relevant information found in the internal knowledge base."
                )
            except Exception as exc:
                # Keep search useful when cache or LLM services are unavailable:
                # return retrieved passages instead of failing the agent action.
                logger.error("CAG+CRAG pipeline failed: {}", exc)
                return self._raw_search(user_query, top_k, threshold)

        return self._raw_search(user_query, top_k, threshold)

    def _raw_search(
                    self,
                    user_query: str,
                    top_k: int = TOP_K_RESULTS,
                    threshold: float = SIMILARITY_THRESHOLD,
                    ) -> str:
        """
        Embed a query and return matching Qdrant chunks without answer generation.

        Args:
            user_query: Question or topic to search for.
            top_k: Maximum number of chunks to retrieve.
            threshold: Minimum similarity score for returned matches.

        Returns:
            Formatted matching chunks, an empty string when there are no
            matches, or an error message if embedding or search fails.
        """
        try:
            query_vector = self.embedder.embed_query(user_query)
        except Exception as exc:
            logger.error("Embedding query failed: {}", exc)
            return f"RAG embedding error: {exc}"

        try:
            results = search_chunk(
                query_vector=query_vector,
                top_k=top_k,
                score_threshold=threshold,
            )
        except Exception as exc:
            logger.error("Qdrant search failed: {}", exc)
            return f"RAG search error: {exc}"

        if not results:
            return ""

        seen_parents: set[str] = set()
        lines: List[str] = [f"Internal KB results ({len(results)} chunks):"]

        for idx, hit in enumerate(results, 1):
            parent_id = hit.get("parent_id")
            # Several matching child chunks can point to the same parent.
            # Include that parent once to avoid repeating the same context.
            if parent_id and parent_id in seen_parents:
                continue
            if parent_id:
                seen_parents.add(parent_id)

            similarity = hit.get("score", 0.0)
            title = hit.get("title") or "Untitled"
            url = hit.get("url") or "N/A"
            # Parent text provides broader context; use the matching chunk only
            # for records that do not have a parent passage.
            text = hit.get("parent_text") or hit.get("chunk_text", "")
            lines.append(f"\n--- Chunk {idx} (similarity {similarity:.2f}) ---")
            lines.append(f"Source: {title} ({url})")
            lines.append(text)

        return "\n".join(lines)

    def warm_cache(self, user_queries: List[Union[str, Dict[str, str]]]) -> int:
        """
        Populate the semantic cache with question strings or explicit FAQ pairs.

        Args:
            user_queries: Questions to generate with CRAG, or dictionaries with
                ``query`` and ``answer`` values to store directly.

        Returns:
            Number of cache entries added or generated, or zero when no LLM
            service is available.
        """
        if self._cag_service is None:
            # Warming requires CRAG to generate answers for query-only inputs.
            return 0
        return self._cag_service.warm_cache(user_queries)

    def cache_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the semantic cache.

        Args:
            None.

        Returns:
            Cache statistics such as entry count, collection, and availability.
        """
        return self._cache.stats()

    def clear_cache(self) -> None:
        """
        Remove all entries from the semantic cache.

        Args:
            None.

        Returns:
            None.
        """
        self._cache.clear()
        logger.info("CAG cache cleared")

    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """
        Run a supported tool action using a parameter dictionary.

        Args:
            action: Action name: ``search``, ``cache_stats``, or ``clear_cache``.
            params: Arguments for the selected action. Search accepts
                ``query`` or ``user_query``.

        Returns:
            Search output, formatted cache statistics, a clear confirmation,
            or a message describing an unknown action or missing query.
        """
        handlers = {
            "cache_stats": lambda: f"CAG cache: {self.cache_stats()}",
            "clear_cache": lambda: (self.clear_cache(), "CAG cache cleared.")[1],
        }

        if action == "search":
            # Agent routers commonly call the query argument "query", while
            # RAGTool.search uses "user_query"; normalize both names here.
            query = (params or {}).get("user_query") or (params or {}).get("query")
            if not isinstance(query, str) or not query.strip():
                return (
                    "RAG search requires a query string but none was provided. "
                    "Please rephrase the question with a specific topic."
                )

            search_options = {
                key: value
                for key, value in (params or {}).items()
                if key in {"top_k", "threshold", "use_cache"} and value is not None
            }
            # Drop router-specific and unsupported fields before calling the
            # typed search API, preventing unexpected keyword arguments.
            return self.search(user_query=query, **search_options)

        handler = handlers.get(action)
        if handler is None:
            return f"Unknown RAG action: {action}. Available: ['search', 'cache_stats', 'clear_cache']"
        return handler()
