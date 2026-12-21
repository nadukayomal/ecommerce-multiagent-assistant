
"""
Episodic Memory Store for the E-commerce Customer Support AI Agent.

This module stores and retrieves complete customer-support conversation
episodes using Supabase PostgreSQL and pgvector.

An episode represents a meaningful interaction between a customer and
the AI support agent. It contains:
    - A short natural-language summary of the interaction.
    - The original conversation turns.
    - Topic tags describing the interaction.
    - The conversation's start and end timestamps.
    - An embedding of the episode summary for semantic retrieval.

Typical use cases:
    - Remembering a previous order-related support conversation.
    - Retrieving an earlier discussion about a return or refund.
    - Understanding the history of a customer's support requests.
    - Providing relevant conversation context to the LangGraph agent.

Important:
    Episodic memory is historical context, not an authoritative source
    for live order, payment, shipment, or return status. Those details
    must be retrieved from the CRM tools when needed.
"""

import json
import time
import uuid

from datetime import datetime, timezone
from typing import List, Optional, Tuple

from loguru import logger
from sqlalchemy import text

from src.memory.memory_schemas import Episode, ConversationTurn
from src.infrastructure.db.supabase_client import (
    get_supabase_session,
    set_user_context,
)


def _to_utc_datetime(timestamp: float) -> datetime:
    """
    Convert a Unix timestamp into a timezone-aware UTC datetime.

    Args:
        timestamp: Unix timestamp expressed in seconds.

    Returns:
        A timezone-aware datetime object in UTC.

    Notes:
        Using UTC consistently avoids timezone-related errors when
        storing and retrieving conversation timestamps.
    """
    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def _parse_json_field(value, default):
    """
    Safely convert a PostgreSQL JSON/JSONB field into a Python object.

    Depending on the database driver and column type, JSON data may
    already be returned as a Python list/dictionary or as a JSON string.

    Args:
        value: Value returned from the database.
        default: Value to return when the database field is NULL.

    Returns:
        The decoded Python object, or the supplied default when empty.
    """
    if value is None:
        return default

    if isinstance(value, (list, dict)):
        return value

    if isinstance(value, str):
        return json.loads(value)

    return default


class EpisodicMemoryStore:
    """
    Store and retrieve customer-support conversation episodes.

    This class provides persistent episodic memory for the e-commerce
    support agent using Supabase PostgreSQL and pgvector.

    Each episode belongs to a customer and contains a conversation
    summary, topic tags, timestamps, and the original conversation turns.

    The summary is converted into an embedding so that the agent can
    retrieve relevant past conversations using semantic similarity.

    Attributes:
        embedder: Embedding model used to convert episode summaries
            and search queries into vector representations.

    Database table:
        mem_episodes

    Expected important columns:
        id, customer_id, session_id, summary, summary_embedding,
        topic_tags, start_at, end_at, turn_count, turns, created_at.
    """

    def __init__(self, embedder):
        """
        Initialize the episodic memory store.

        Args:
            embedder: An embedding model that supports:
                - embed_documents(texts)
                - embed_query(text)

        Example:
            store = EpisodicMemoryStore(embedder=embedding_model)
        """
        self.embedder = embedder

        logger.info(
            "Episodic memory store initialized (Supabase + pgvector)"
        )

    def store_episode(self, episode: Episode) -> None:
        """
        Generate an embedding and persist a conversation episode.

        The episode summary is embedded and stored alongside the original
        conversation data. The embedding enables future semantic searches.

        If an episode with the same ID already exists, its summary,
        embedding, tags, turn count, and conversation turns are updated.

        Args:
            episode: Episode object containing the customer ID, session ID,
                summary, topic tags, timestamps, and conversation turns.

        Returns:
            None.

        Raises:
            Exception: Re-raises database, serialization, or embedding
                errors after rolling back the transaction.

        Important:
            The customer identity used for database access must be
            validated by the backend. Do not trust a customer ID supplied
            directly by an unauthenticated frontend request.
        """
        if not episode.summary or not episode.summary.strip():
            raise ValueError("Episode summary cannot be empty.")

        session = get_supabase_session()

        try:
            set_user_context(episode.customer_id)

            embeddings = self.embedder.embed_documents(
                [episode.summary]
            )

            if len(embeddings) != 1:
                raise ValueError(
                    "Expected exactly one embedding for the episode summary."
                )

            embedding = embeddings[0]

            session.execute(
                text("""
                    INSERT INTO mem_episodes (
                        id,
                        customer_id,
                        session_id,
                        summary,
                        summary_embedding,
                        topic_tags,
                        start_at,
                        end_at,
                        turn_count,
                        turns,
                        created_at
                    )
                    VALUES (
                        :id,
                        :customer_id,
                        :session_id,
                        :summary,
                        CAST(:summary_embedding AS vector),
                        CAST(:topic_tags AS jsonb),
                        :start_at,
                        :end_at,
                        :turn_count,
                        CAST(:turns AS jsonb),
                        :created_at
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        summary = EXCLUDED.summary,
                        summary_embedding = EXCLUDED.summary_embedding,
                        topic_tags = EXCLUDED.topic_tags,
                        turn_count = EXCLUDED.turn_count,
                        turns = EXCLUDED.turns
                    WHERE mem_episodes.customer_id = EXCLUDED.customer_id
                """),
                {
                    "id": episode.id,
                    "customer_id": episode.customer_id,
                    "session_id": episode.session_id,
                    "summary": episode.summary,
                    "summary_embedding": str(embedding),
                    "topic_tags": json.dumps(episode.topic_tags),
                    "start_at": _to_utc_datetime(episode.start_at),
                    "end_at": _to_utc_datetime(episode.end_at),
                    "turn_count": episode.turn_count,
                    "turns": json.dumps([
                        turn.to_dict() for turn in episode.turns
                    ]),
                    "created_at": datetime.now(timezone.utc),
                },
            )

            session.commit()

            logger.info(
                "Stored episode {} for customer {} ({} turns)",
                episode.id,
                episode.customer_id,
                episode.turn_count,
            )

        except Exception:
            session.rollback()
            logger.exception(
                "Failed to store episode {} for customer {}",
                episode.id,
                episode.customer_id,
            )
            raise

        finally:
            session.close()

    def query_episodes(
        self,
        customer_id: str,
        query: str,
        k: int = 3,
        threshold: float = 0.5,
        time_range: Optional[Tuple[float, float]] = None,
    ) -> List[Episode]:
        """
        Retrieve past episodes that are semantically relevant to a query.

        The query is converted into an embedding. PostgreSQL pgvector
        compares that embedding with stored episode-summary embeddings
        using cosine distance.

        Args:
            customer_id: ID of the customer whose episodes may be searched.
            query: Natural-language description of the past interaction
                being searched for.
            k: Maximum number of episodes to retrieve. Defaults to 3.
            threshold: Minimum cosine similarity required for a result.
                Defaults to 0.5. The appropriate value depends on the
                embedding model and retrieval evaluation.
            time_range: Optional tuple of (start_timestamp, end_timestamp).
                When provided, only episodes fully contained in this
                time range are considered.

        Returns:
            A list of Episode objects ordered by semantic relevance.

        Raises:
            ValueError: If the query is empty or retrieval parameters
                are invalid.
            Exception: Re-raises embedding or database errors.

        Example:
            episodes = store.query_episodes(
                customer_id="customer-123",
                query="Previous conversation about a delayed laptop order",
                k=3,
                threshold=0.65,
            )
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if time_range and time_range[0] > time_range[1]:
            raise ValueError("time_range start must not exceed its end.")

        session = get_supabase_session()

        try:
            set_user_context(customer_id)

            query_embedding = self.embedder.embed_query(query)

            time_filter = ""
            params = {
                "query_embedding": str(query_embedding),
                "customer_id": customer_id,
                "threshold": threshold,
                "k": k,
            }

            if time_range is not None:
                time_filter = """
                    AND start_at >= :start_filter
                    AND end_at <= :end_filter
                """
                params["start_filter"] = _to_utc_datetime(time_range[0])
                params["end_filter"] = _to_utc_datetime(time_range[1])

            results = session.execute(
                text(f"""
                    SELECT
                        id,
                        customer_id,
                        session_id,
                        summary,
                        topic_tags,
                        start_at,
                        end_at,
                        turn_count,
                        turns,
                        1 - (
                            summary_embedding
                            <=> CAST(:query_embedding AS vector)
                        ) AS similarity
                    FROM mem_episodes
                    WHERE customer_id = :customer_id
                    {time_filter}
                    AND 1 - (
                        summary_embedding
                        <=> CAST(:query_embedding AS vector)
                    ) >= :threshold
                    ORDER BY
                        summary_embedding
                        <=> CAST(:query_embedding AS vector)
                    LIMIT :k
                """),
                params,
            ).fetchall()

            episodes = []

            for result in results:
                turns_data = _parse_json_field(result.turns, [])
                tags_data = _parse_json_field(result.topic_tags, [])

                turns = [
                    ConversationTurn.from_dict(turn_data)
                    for turn_data in turns_data
                ]

                episode = Episode(
                    id=str(result.id),
                    user_id=str(result.customer_id),
                    customer_id=str(result.customer_id),
                    session_id=result.session_id,
                    summary=result.summary,
                    topic_tags=tags_data,
                    start_at=result.start_at.timestamp(),
                    end_at=result.end_at.timestamp(),
                    turn_count=result.turn_count,
                    turns=turns,
                )

                episodes.append(episode)

            logger.info(
                "Retrieved {} relevant episodes for customer {}",
                len(episodes),
                customer_id,
            )

            return episodes

        except Exception:
            logger.exception(
                "Failed to query episodes for customer {}",
                customer_id,
            )
            raise

        finally:
            session.close()

    def get_episode_by_session(
        self,
        customer_id: str,
        session_id: str,
    ) -> Optional[Episode]:
        """
        Retrieve the most recent episode for a customer's session.

        This method uses exact session matching rather than semantic
        similarity. It is useful when the application needs to reload
        the conversation history associated with a known session.

        Args:
            customer_id: ID of the customer who owns the episode.
            session_id: Identifier of the conversation session.

        Returns:
            The matching Episode, or None if no episode exists.

        Raises:
            Exception: Re-raises database or deserialization errors.
        """
        session = get_supabase_session()

        try:
            set_user_context(customer_id)

            result = session.execute(
                text("""
                    SELECT
                        id,
                        customer_id,
                        session_id,
                        summary,
                        topic_tags,
                        start_at,
                        end_at,
                        turn_count,
                        turns
                    FROM mem_episodes
                    WHERE customer_id = :customer_id
                      AND session_id = :session_id
                    ORDER BY start_at DESC
                    LIMIT 1
                """),
                {
                    "customer_id": customer_id,
                    "session_id": session_id,
                },
            ).fetchone()

            if result is None:
                return None

            turns_data = _parse_json_field(result.turns, [])
            tags_data = _parse_json_field(result.topic_tags, [])

            turns = [
                ConversationTurn.from_dict(turn_data)
                for turn_data in turns_data
            ]

            return Episode(
                id=str(result.id),
                user_id=str(result.customer_id),
                customer_id=str(result.customer_id),
                session_id=result.session_id,
                summary=result.summary,
                topic_tags=tags_data,
                start_at=result.start_at.timestamp(),
                end_at=result.end_at.timestamp(),
                turn_count=result.turn_count,
                turns=turns,
            )

        except Exception:
            logger.exception(
                "Failed to retrieve episode for customer {} and session {}",
                customer_id,
                session_id,
            )
            raise

        finally:
            session.close()

    def list_recent_episodes(
        self,
        customer_id: str,
        limit: int = 10,
        days_ago: int = 30,
    ) -> List[Episode]:
        """
        List a customer's most recent conversation episodes.

        Episodes are ordered from newest to oldest and restricted to
        the requested lookback period.

        Args:
            customer_id: ID of the customer whose history is requested.
            limit: Maximum number of episodes to return. Defaults to 10.
            days_ago: Number of days to look back from the current UTC time.
                Defaults to 30.

        Returns:
            A list of Episode objects ordered by start time descending.

        Raises:
            ValueError: If limit is not positive or days_ago is negative.
            Exception: Re-raises database or deserialization errors.
        """
        if limit <= 0:
            raise ValueError("limit must be greater than zero.")

        if days_ago < 0:
            raise ValueError("days_ago cannot be negative.")

        session = get_supabase_session()

        try:
            set_user_context(customer_id)

            cutoff_time = _to_utc_datetime(
                time.time() - (days_ago * 86400)
            )

            results = session.execute(
                text("""
                    SELECT
                        id,
                        customer_id,
                        session_id,
                        summary,
                        topic_tags,
                        start_at,
                        end_at,
                        turn_count,
                        turns
                    FROM mem_episodes
                    WHERE customer_id = :customer_id
                      AND start_at >= :cutoff
                    ORDER BY start_at DESC
                    LIMIT :limit
                """),
                {
                    "customer_id": customer_id,
                    "cutoff": cutoff_time,
                    "limit": limit,
                },
            ).fetchall()

            episodes = []

            for result in results:
                turns_data = _parse_json_field(result.turns, [])
                tags_data = _parse_json_field(result.topic_tags, [])

                turns = [
                    ConversationTurn.from_dict(turn_data)
                    for turn_data in turns_data
                ]

                episodes.append(
                    Episode(
                        id=str(result.id),
                        user_id=str(result.customer_id),
                        customer_id=str(result.customer_id),
                        session_id=result.session_id,
                        summary=result.summary,
                        topic_tags=tags_data,
                        start_at=result.start_at.timestamp(),
                        end_at=result.end_at.timestamp(),
                        turn_count=result.turn_count,
                        turns=turns,
                    )
                )

            logger.info(
                "Retrieved {} recent episodes for customer {}",
                len(episodes),
                customer_id,
            )

            return episodes

        except Exception:
            logger.exception(
                "Failed to list recent episodes for customer {}",
                customer_id,
            )
            raise

        finally:
            session.close()


def create_episode_from_turns(
    customer_id: str,
    session_id: str,
    turns: List[ConversationTurn],
    llm=None,
) -> Episode:
    """
    Create an episodic-memory record from conversation turns.

    This function converts a completed conversation into a structured
    Episode. It generates a concise summary, identifies e-commerce
    topics, and records the conversation's timestamps.

    When an LLM is supplied, it summarizes the conversation. If summary
    generation fails, a basic fallback summary is used.

    Args:
        customer_id: ID of the customer who participated in the session.
        session_id: Identifier of the conversation session.
        turns: Ordered list of ConversationTurn objects. The first and
            last turns determine the episode's start and end timestamps.
        llm: Optional language model supporting an invoke(prompt) method.

    Returns:
        An Episode object ready to be stored using
        EpisodicMemoryStore.store_episode().

    Raises:
        ValueError: If the turns list is empty.

    Important:
        The summary should capture the customer's support intent and
        outcome, not expose passwords, full payment-card details, or
        authentication secrets. Transactional facts should be verified
        against the CRM before the agent acts on them.
    """
    if not turns:
        raise ValueError(
            "Cannot create an episode from an empty turns list."
        )

    episode_id = str(uuid.uuid4())

    start_at = turns[0].ts
    end_at = turns[-1].ts
    turn_count = len(turns)

    conversation_text = "\n".join(
        f"{turn.role}: {turn.content}"
        for turn in turns
    )

    if llm is not None:
        prompt = f"""
        You are summarizing a conversation between an e-commerce customer
        and a customer-support AI agent.
        
        Summarize the interaction in 1-3 concise sentences.
        
        Focus on:
        - The customer's main question or support issue.
        - Relevant product, order, delivery, payment, or return topics.
        - Actions taken by the support agent.
        - The outcome or unresolved issue.
        
        Do not invent facts.
        Do not treat old order or shipment information as current status.
        Do not include passwords, authentication secrets, or full payment details.
        
        Conversation:
        {conversation_text}
        
        Episode summary:
        """.strip()

        try:
            response = llm.invoke(prompt)

            summary = (
                response.content
                if hasattr(response, "content")
                else str(response)
            )

            summary = summary.strip()

            if not summary:
                raise ValueError("The LLM returned an empty summary.")

        except Exception:
            logger.exception(
                "LLM episode summarization failed for session {}",
                session_id,
            )

            summary = (
                f"Customer-support conversation with {turn_count} turns "
                f"from session {session_id}."
            )

    else:
        summary = (
            f"Customer-support conversation with {turn_count} turns "
            f"from session {session_id}."
        )

    # Identify broad e-commerce topics using simple keyword matching.
    # These tags are useful metadata; they are not a replacement for
    # semantic search or a more advanced topic-classification model.
    keywords = [
        "order",
        "product",
        "purchase",
        "delivery",
        "shipping",
        "tracking",
        "payment",
        "refund",
        "return",
        "exchange",
        "cancellation",
        "support ticket",
        "complaint",
        "discount",
        "promotion",
        "warranty",
    ]

    conversation_lower = " ".join(
        turn.content.lower()
        for turn in turns
    )

    topic_tags = [
        keyword
        for keyword in keywords
        if keyword in conversation_lower
    ]

    return Episode(
        id=episode_id,
        customer_id=customer_id,
        session_id=session_id,
        turns=turns,
        summary=summary,
        topic_tags=topic_tags,
        start_at=start_at,
        end_at=end_at,
        turn_count=turn_count,
    )
