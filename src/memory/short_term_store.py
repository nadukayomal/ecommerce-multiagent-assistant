
"""
Short-term memory store using Supabase.

Stores recent customer conversations with TTL and
a maximum turn limit per session.
"""

import time
from datetime import datetime, timedelta
from typing import List

from loguru import logger
from sqlalchemy import text

from src.memory.memory_schemas import ConversationTurn


class ShortTermMemoryStore:
    """Manage recent conversation history in Supabase."""

    def __init__(
        self,
        supabase_session_factory=None,
        max_turns: int = 50,
        ttl_seconds: int = 86400,
    ) -> None:
        """
        Initialize the short-term conversation store.

        Args:
            supabase_session_factory: Session factory for Supabase SQLAlchemy.
                When omitted, it is loaded from ``sql_client``.
            max_turns: Maximum turns retained for a user/session pair.
            ttl_seconds: Number of seconds before a turn expires.

        Returns:
            None.
        """
        if supabase_session_factory is None:
            from src.infrastructure.db.supabase_client import get_supabase_session
            supabase_session_factory = get_supabase_session

        self.supabase_session_factory = supabase_session_factory
        self.max_turns = max_turns
        self.ttl_seconds = ttl_seconds
        logger.debug("Short-term memory initialized")

    def add(self, user_id: str, session_id: str, turn: ConversationTurn) -> None:
        """
        Add a turn using the store's configured memory limits.

        Args:
            user_id: ID of the customer who owns the turn.
            session_id: Conversation session containing the turn.
            turn: Conversation message to store.

        Returns:
            None.
        """

        turn.user_id = user_id
        turn.session_id = session_id
        turn.created_at = time.time()

        self.append(turn, self.max_turns, self.ttl_seconds)

    def append(self, turn: ConversationTurn, max_turns: int, ttl_seconds: int) -> None:
        """Store a turn and remove older entries."""

        session = self.supabase_session_factory()

        try:
            ttl_at = datetime.now() + timedelta(seconds=ttl_seconds)

            session.execute(
                text("""
                    INSERT INTO st_turns
                    (user_id, session_id, role, content, ttl_at)
                    VALUES (:user_id, :session_id, :role, :content, :ttl_at)
                """),
                {
                    "user_id": turn.user_id,
                    "session_id": turn.session_id,
                    "role": turn.role,
                    "content": turn.content,
                    "ttl_at": ttl_at,
                },
            )

            session.execute(
                text("""
                    DELETE FROM st_turns
                    WHERE id IN (
                        SELECT id FROM st_turns
                        WHERE user_id = :user_id
                          AND session_id = :session_id
                        ORDER BY created_at DESC
                        OFFSET :max_turns
                    )
                """),
                {
                    "user_id": turn.user_id,
                    "session_id": turn.session_id,
                    "max_turns": max_turns,
                },
            )

            session.commit()
            logger.debug("Stored short-term memory: {}", turn.session_id)

        except Exception as e:
            session.rollback()
            logger.error("Failed to store conversation: {}", e)
            raise

        finally:
            session.close()

    def recent(self, user_id: str, session_id: str, k: int) -> List[ConversationTurn]:
        """Retrieve the latest valid conversation turns."""

        session = self.supabase_session_factory()

        try:
            results = session.execute(
                text("""
                    SELECT role, content, created_at
                    FROM st_turns
                    WHERE user_id = :user_id
                      AND session_id = :session_id
                      AND (ttl_at IS NULL OR ttl_at > NOW())
                    ORDER BY created_at DESC
                    LIMIT :k
                """),
                {"user_id": user_id, "session_id": session_id, "k": k},
            ).fetchall()

            return [
                ConversationTurn(
                    role=row.role,
                    content=row.content,
                    user_id=user_id,
                    session_id=session_id,
                    created_at=row.created_at.timestamp() if row.created_at else time.time(),
                )
                for row in reversed(results)
            ]

        except Exception as e:
            logger.error("Failed to retrieve conversation: {}", e)
            return []

        finally:
            session.close()

    def clear(self, user_id: str, session_id: str) -> None:
        """Delete conversation history for a session."""

        session = self.supabase_session_factory()

        try:
            session.execute(
                text("""
                    DELETE FROM st_turns
                    WHERE user_id = :user_id
                      AND session_id = :session_id
                """),
                {"user_id": user_id, "session_id": session_id},
            )

            session.commit()
            logger.info("Cleared conversation: {}", session_id)

        except Exception as e:
            session.rollback()
            logger.error("Failed to clear memory: {}", e)
            raise

        finally:
            session.close()
