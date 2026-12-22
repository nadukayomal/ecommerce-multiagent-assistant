"""Customer-support chat endpoints backed by the LangGraph agent."""

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from loguru import logger

from src.api.deps import get_agent, get_st_store
from src.api.routers.chat_sessions import touch_session_sync
from src.api.schema import (
    ChatRequest,
    ChatResetRequest,
    ChatResetResponse,
    ChatResponse,
    SessionTurnsResponse,
    SessionWarmupRequest,
    SessionWarmupResponse,
    TurnItem,
)


router = APIRouter(tags=["Chat"])
_CACHE_MAX_TURNS = 6
_CHAT_ROUTES = {
    "cag_hit",
    "crm",
    "rag",
    "web_search",
    "direct",
    "multi",
    "out_of_scope",
}


def _cache_key(user_id: str, session_id: str) -> tuple[str, str]:
    """Create the in-memory cache key for one user's chat session."""
    return user_id, session_id


def _turn_item(turn: Any) -> TurnItem:
    """Convert a stored conversation turn to its API representation."""
    role = getattr(turn, "role", "user")
    if role not in {"user", "assistant", "system", "tool"}:
        role = "user"
    return TurnItem(
        role=role,
        content=str(getattr(turn, "content", "")),
        ts=float(getattr(turn, "created_at", 0.0) or 0.0),
    )


def _as_response(result: Any) -> ChatResponse:
    """Map the agent result to the stable public chat response schema."""
    routes = list(getattr(result, "routes", []) or [])
    route = getattr(result, "route", "direct")
    if route not in _CHAT_ROUTES:
        route = "direct"
    if len(routes) > 1:
        route = "multi"
    return ChatResponse(
        answer=str(getattr(result, "answer", "")),
        route=route,
        routes=routes,
        cached=False,
        latency_ms=int(getattr(result, "latency_ms", 0) or 0),
        timings={},
        model_used=None,
    )


async def _run_chat(
    req: ChatRequest,
    agent: Any,
) -> ChatResponse:
    """Ensure a conversation exists, then run the support agent."""
    await asyncio.to_thread(touch_session_sync, req.user_id, req.session_id)
    result = await agent.achat(
        user_message=req.message,
        user_id=req.user_id,
        session_id=req.session_id,
    )
    return _as_response(result)


def _touch_after_chat(user_id: str, session_id: str) -> None:
    """Refresh conversation activity after a successful chat turn."""
    touch_session_sync(user_id, session_id)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    background: BackgroundTasks,
    agent=Depends(get_agent),
) -> ChatResponse:
    """Send a customer message through the e-commerce support agent.

    Args:
        req: Customer ID, session ID, and message.
        background: Background work executed after the response is sent.
        agent: Configured LangGraph support orchestrator.

    Returns:
        The agent's answer, selected routes, and processing latency.

    Raises:
        HTTPException: If the support agent fails to process the message.
    """
    try:
        response = await _run_chat(req, agent)
    except Exception as exc:
        logger.exception("Customer-support chat failed: {}", exc)
        raise HTTPException(
            status_code=500,
            detail="The support assistant could not process this message.",
        ) from exc

    background.add_task(_touch_after_chat, req.user_id, req.session_id)
    return response


@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    background: BackgroundTasks,
    agent=Depends(get_agent),
) -> StreamingResponse:
    """Stream status and the final answer as server-sent events.

    The agent currently returns a completed answer rather than token-level
    output, so this endpoint emits a start event followed by its final result.
    """
    async def event_generator():
        yield ": stream-open\n\n"
        yield 'data: {"type":"start"}\n\n'
        try:
            response = await _run_chat(req, agent)
            background.add_task(_touch_after_chat, req.user_id, req.session_id)
            payload = response.model_dump()
            payload["type"] = "final"
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("Streaming customer-support chat failed.")
            payload = {
                "type": "error",
                "status": 500,
                "message": "The support assistant could not process this message.",
            }
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "cache-control": "no-cache",
            "x-accel-buffering": "no",
            "connection": "keep-alive",
        },
        background=background,
    )


@router.post("/chat/reset", response_model=ChatResetResponse)
async def chat_reset(
    req: ChatResetRequest,
    request: Request,
    st_store=Depends(get_st_store),
) -> ChatResetResponse:
    """Clear the stored short-term conversation turns for a session.

    Args:
        req: User and session whose short-term memory should be cleared.
        request: Incoming request used to access the optional session cache.
        st_store: Configured short-term conversation store.

    Returns:
        Confirmation and the identifiers of the cleared conversation.
    """
    await asyncio.to_thread(st_store.clear, req.user_id, req.session_id)
    cache = getattr(request.app.state, "session_cache", None)
    if isinstance(cache, dict):
        cache.pop(_cache_key(req.user_id, req.session_id), None)
    return ChatResetResponse(
        cleared=True,
        user_id=req.user_id,
        session_id=req.session_id,
    )


@router.post("/sessions/warmup", response_model=SessionWarmupResponse)
async def session_warmup(
    req: SessionWarmupRequest,
    request: Request,
    agent=Depends(get_agent),
) -> SessionWarmupResponse:
    """Load recent short-term turns into the in-process session cache.

    Args:
        req: User and conversation to warm.
        request: Incoming request used to access application state.
        agent: Configured agent containing the short-term memory store.

    Returns:
        Warmup status and the number of cached turns.
    """
    started = time.perf_counter()
    turns = await asyncio.to_thread(
        agent.st_store.recent,
        req.user_id,
        req.session_id,
        _CACHE_MAX_TURNS,
    )
    cache = getattr(request.app.state, "session_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        request.app.state.session_cache = cache
    cache[_cache_key(req.user_id, req.session_id)] = {
        "st_turns": list(turns or []),
    }
    return SessionWarmupResponse(
        warmed=True,
        customer_loaded=False,
        st_turn_count=len(turns or []),
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


@router.get("/sessions/{session_id}/turns", response_model=SessionTurnsResponse)
async def session_turns(
    session_id: str,
    user_id: str,
    limit: int = 20,
    st_store=Depends(get_st_store),
) -> SessionTurnsResponse:
    """Return the recent turns for a specified user and session.

    Args:
        session_id: Conversation to retrieve.
        user_id: User identity that owns the conversation.
        limit: Maximum number of turns to return.
        st_store: Configured short-term conversation store.

    Returns:
        Recent turns in chronological order.
    """
    turns = await asyncio.to_thread(st_store.recent, user_id, session_id, limit)
    items = [_turn_item(turn) for turn in (turns or [])]
    return SessionTurnsResponse(
        user_id=user_id,
        session_id=session_id,
        turn_count=len(items),
        turns=items,
    )
