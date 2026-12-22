"""Customer-support chat-session endpoints for the conversation sidebar.

Session records use the existing ``conversations`` table. The display title,
archive flag, and last-activity timestamp are stored in its JSON metadata,
while actual messages remain in ``st_turns``. Deleting a conversation relies
on the database foreign key to cascade-delete its turns.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from loguru import logger
from sqlalchemy import text
from sqlalchemy.engine import Row

from src.api.schema import (
    ChatSessionCreateRequest,
    ChatSessionListResponse,
    ChatSessionMeta,
    ChatSessionUpdateRequest,
)
from src.infrastructure.db.sql_client import get_session


router = APIRouter(prefix="/chat_sessions", tags=["Chat sessions"])

_SESSION_SELECT = """
    SELECT
        conversations.session_id,
        conversations.user_id,
        conversations.metadata,
        COALESCE(
            conversations.metadata->>'title',
            'Customer support conversation'
        ) AS title,
        COALESCE(
            NULLIF(conversations.metadata->>'last_message_at', '')::bigint,
            (
                SELECT EXTRACT(EPOCH FROM MAX(turn.created_at))::bigint
                FROM st_turns AS turn
                WHERE turn.session_id = conversations.session_id
            )
        ) AS last_message_at,
        COALESCE(
            NULLIF(conversations.metadata->>'created_at', '')::bigint,
            EXTRACT(EPOCH FROM conversations.created_at)::bigint
        ) AS created_at,
        COALESCE(
            NULLIF(conversations.metadata->>'updated_at', '')::bigint,
            EXTRACT(EPOCH FROM conversations.created_at)::bigint
        ) AS updated_at,
        CASE
            WHEN conversations.metadata->>'archived' IN ('1', 'true', 'TRUE')
            THEN 1
            ELSE 0
        END AS archived
    FROM conversations
"""


def _session_db():
    """Open a database session for conversation metadata operations.

    Returns:
        A SQLAlchemy session connected to the configured Supabase database.
    """
    return get_session()


def _set_user_context(session: Any, user_id: str) -> None:
    """Set transaction-local user context required by conversation RLS.

    Args:
        session: Active SQLAlchemy session and transaction.
        user_id: User identity whose conversation rows are being accessed.

    Returns:
        None.
    """
    session.execute(
        text("SELECT set_config('app.user_id', :user_id, true)"),
        {"user_id": user_id},
    )


def _to_meta(row: Row[Any]) -> ChatSessionMeta:
    """Convert a database conversation row to the API response model.

    Args:
        row: Conversation row selected by ``_SESSION_SELECT``.

    Returns:
        Chat-session metadata for the API response.
    """
    values = row._mapping
    return ChatSessionMeta(
        session_id=values["session_id"],
        user_id=values["user_id"],
        title=values["title"],
        last_message_at=values["last_message_at"],
        created_at=int(values["created_at"] or 0),
        updated_at=int(values["updated_at"] or 0),
        archived=int(values["archived"] or 0),
    )


def _gen_session_id() -> str:
    """Generate a unique customer-support conversation identifier.

    Returns:
        A session ID with an ``s_`` prefix.
    """
    return f"s_{uuid.uuid4().hex[:10]}"


def _default_title() -> str:
    """Create a default title using the current UTC time.

    Returns:
        A customer-support conversation title.
    """
    now = datetime.now(timezone.utc)
    return f"Support conversation {now.strftime('%Y-%m-%d %H:%M UTC')}"


def touch_session_sync(user_id: str, session_id: str) -> None:
    """Create or update a customer's conversation activity timestamp.

    If the session already exists, it is updated only when it belongs to the
    supplied user. If the session ID belongs to another user, the update is
    rejected and logged.

    Args:
        user_id: User identifier that owns the support conversation.
        session_id: Conversation session identifier.

    Returns:
        None.
    """
    session = _session_db()
    now = int(time.time())
    metadata = {
        "title": _default_title(),
        "last_message_at": now,
        "created_at": now,
        "updated_at": now,
        "archived": 0,
    }
    try:
        _set_user_context(session, user_id)
        result = session.execute(
            text("""
                INSERT INTO conversations (user_id, session_id, metadata)
                VALUES (:user_id, :session_id, CAST(:metadata AS jsonb))
                ON CONFLICT (session_id) DO UPDATE
                SET metadata = conversations.metadata || jsonb_build_object(
                    'last_message_at', :last_message_at,
                    'updated_at', :last_message_at
                )
                WHERE conversations.user_id = EXCLUDED.user_id
                RETURNING session_id
            """),
            {
                "user_id": user_id,
                "session_id": session_id,
                "metadata": json.dumps(metadata),
                "last_message_at": now,
            },
        )
        if result.fetchone() is None:
            raise ValueError("Session ID is already owned by another user.")
        session.commit()
    except Exception:
        session.rollback()
        logger.exception(
            "Could not update support session activity for {}/{}",
            user_id,
            session_id,
        )
    finally:
        session.close()


@router.get("", response_model=ChatSessionListResponse)
async def list_sessions(
    user_id: str = Query(..., min_length=1),
    include_archived: bool = Query(False),
    limit: int = Query(100, ge=1, le=500),
) -> ChatSessionListResponse:
    """List a user's support conversations by recent activity.

    Args:
        user_id: User whose conversation sessions are requested.
        include_archived: Whether archived conversations should be included.
        limit: Maximum number of sessions to return.

    Returns:
        A list of chat-session metadata.
    """
    def _query() -> list[Row[Any]]:
        session = _session_db()
        try:
            _set_user_context(session, user_id)
            statement = text(_SESSION_SELECT + """
                WHERE conversations.user_id = :user_id
                  AND (
                      :include_archived
                      OR COALESCE(conversations.metadata->>'archived', '0')
                         NOT IN ('1', 'true', 'TRUE')
                  )
                ORDER BY last_message_at DESC NULLS LAST, created_at DESC
                LIMIT :limit
            """)
            rows = session.execute(
                statement,
                {
                    "user_id": user_id,
                    "include_archived": include_archived,
                    "limit": limit,
                },
            ).fetchall()
            session.commit()
            return rows
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    rows = await asyncio.to_thread(_query)
    return ChatSessionListResponse(sessions=[_to_meta(row) for row in rows])


@router.post("", response_model=ChatSessionMeta, status_code=201)
async def create_session(req: ChatSessionCreateRequest) -> ChatSessionMeta:
    """Create a conversation session, or return an existing owned session.

    Args:
        req: User ID and optional title/session ID for the new conversation.

    Returns:
        The created or already-existing session metadata.

    Raises:
        HTTPException: If the supplied session ID belongs to another user.
    """
    def _insert() -> Optional[Row[Any]]:
        session_id = req.session_id or _gen_session_id()
        now = int(time.time())
        metadata = {
            "title": (req.title or "").strip() or _default_title(),
            "last_message_at": None,
            "created_at": now,
            "updated_at": now,
            "archived": 0,
        }
        session = _session_db()
        try:
            _set_user_context(session, req.user_id)
            session.execute(
                text("""
                    INSERT INTO conversations (user_id, session_id, metadata)
                    VALUES (:user_id, :session_id, CAST(:metadata AS jsonb))
                    ON CONFLICT (session_id) DO NOTHING
                """),
                {
                    "user_id": req.user_id,
                    "session_id": session_id,
                    "metadata": json.dumps(metadata),
                },
            )
            row = session.execute(
                text(_SESSION_SELECT + """
                    WHERE conversations.session_id = :session_id
                      AND conversations.user_id = :user_id
                """),
                {"session_id": session_id, "user_id": req.user_id},
            ).fetchone()
            session.commit()
            return row
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    row = await asyncio.to_thread(_insert)
    if row is None:
        raise HTTPException(
            status_code=409,
            detail="The requested session ID is already in use.",
        )
    return _to_meta(row)


@router.patch("/{session_id}", response_model=ChatSessionMeta)
async def update_session(
    session_id: str,
    req: ChatSessionUpdateRequest,
) -> ChatSessionMeta:
    """Rename or archive one of the user's conversations.

    Args:
        session_id: Conversation session to update.
        req: Owning user ID and optional title/archive changes.

    Returns:
        Updated session metadata.

    Raises:
        HTTPException: If no session owned by the user exists.
    """
    def _update() -> Optional[Row[Any]]:
        session = _session_db()
        try:
            _set_user_context(session, req.user_id)
            existing = session.execute(
                text("""
                    SELECT metadata
                    FROM conversations
                    WHERE session_id = :session_id AND user_id = :user_id
                """),
                {"session_id": session_id, "user_id": req.user_id},
            ).fetchone()
            if existing is None:
                return None

            metadata = dict(existing._mapping["metadata"] or {})
            now = int(time.time())
            if req.title is not None and req.title.strip():
                metadata["title"] = req.title.strip()
            if req.archived is not None:
                metadata["archived"] = int(bool(req.archived))
            metadata["updated_at"] = now

            session.execute(
                text("""
                    UPDATE conversations
                    SET metadata = CAST(:metadata AS jsonb)
                    WHERE session_id = :session_id AND user_id = :user_id
                """),
                {
                    "metadata": json.dumps(metadata),
                    "session_id": session_id,
                    "user_id": req.user_id,
                },
            )
            row = session.execute(
                text(_SESSION_SELECT + """
                    WHERE conversations.session_id = :session_id
                      AND conversations.user_id = :user_id
                """),
                {"session_id": session_id, "user_id": req.user_id},
            ).fetchone()
            session.commit()
            return row
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    row = await asyncio.to_thread(_update)
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return _to_meta(row)


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    request: Request,
    user_id: str = Query(..., min_length=1),
) -> dict[str, Any]:
    """Delete a user's conversation and its cascading short-term turns.

    Args:
        session_id: Conversation session to delete.
        request: Incoming request, used to clear an optional session cache.
        user_id: User ID that owns the conversation.

    Returns:
        Confirmation containing the deleted session ID.

    Raises:
        HTTPException: If the user's conversation does not exist.
    """
    def _delete() -> bool:
        session = _session_db()
        try:
            _set_user_context(session, user_id)
            result = session.execute(
                text("""
                    DELETE FROM conversations
                    WHERE session_id = :session_id AND user_id = :user_id
                    RETURNING session_id
                """),
                {"session_id": session_id, "user_id": user_id},
            )
            deleted = result.fetchone() is not None
            session.commit()
            return deleted
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    deleted = await asyncio.to_thread(_delete)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")

    # The session cache is optional; clear only entries keyed by this session.
    cache = getattr(request.app.state, "session_cache", None)
    if isinstance(cache, dict):
        for key in list(cache):
            if isinstance(key, tuple) and len(key) > 1 and key[1] == session_id:
                cache.pop(key, None)

    return {"deleted": True, "session_id": session_id}
