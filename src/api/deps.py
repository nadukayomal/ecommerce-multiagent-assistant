"""FastAPI dependency getters for e-commerce customer-support services.

The API lifespan initializes shared agent, CRM, retrieval, cache, and memory
services and stores them on ``app.state``. Route handlers use these getters
to retrieve the configured service for each request.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any
from fastapi import HTTPException, Request


if TYPE_CHECKING:
    from src.agents.orchestrator import AgentOrchestrator


def _state_attr(request: Request, name: str) -> Any:
    """
    Get an initialized service from application state.

    Args:
        request: Incoming API request containing the FastAPI application.
        name: Name of the service stored on ``app.state``.

    Returns:
        The initialized service instance.

    Raises:
        HTTPException: If the service is not initialized (HTTP 503).
    """
    value = getattr(request.app.state, name, None)
    if value is None:
        raise HTTPException(
            status_code=503,
            detail=f"API service unavailable: {name} is not initialized",
        )
    return value


def get_agent(request: Request) -> "AgentOrchestrator":
    """Return the LangGraph customer-support agent.

    Args:
        request: Incoming API request.

    Returns:
        The initialized agent orchestrator.

    Raises:
        HTTPException: If the agent is not initialized (HTTP 503).
    """
    return _state_attr(request, "agent")


def get_crm_tool(request: Request):
    """Return the configured customer, product, order, and returns tool.

    Args:
        request: Incoming API request.

    Returns:
        The agent's CRM tool.

    Raises:
        HTTPException: If the agent or its CRM tool is unavailable.
    """
    agent = get_agent(request)
    if agent.crm_tool is None:
        raise HTTPException(status_code=503, detail="CRM tool not configured")
    return agent.crm_tool


def get_rag_tool(request: Request):
    """Return the configured store knowledge-base search tool.

    Args:
        request: Incoming API request.

    Returns:
        The agent's RAG tool.

    Raises:
        HTTPException: If the agent or its RAG tool is unavailable.
    """
    agent = get_agent(request)
    if agent.rag_tool is None:
        raise HTTPException(status_code=503, detail="RAG tool not configured")
    return agent.rag_tool


def get_web_tool(request: Request):
    """Return the configured public web-search tool.

    Args:
        request: Incoming API request.

    Returns:
        The agent's web-search tool.

    Raises:
        HTTPException: If the agent or its web-search tool is unavailable.
    """
    agent = get_agent(request)
    if agent.web_tool is None:
        raise HTTPException(status_code=503, detail="Web search tool not configured")
    return agent.web_tool


def get_cag_cache(request: Request):
    """Return the shared semantic cache used for stable support answers.

    Args:
        request: Incoming API request.

    Returns:
        The initialized CAG cache.

    Raises:
        HTTPException: If the cache is not initialized (HTTP 503).
    """
    return _state_attr(request, "cag_cache")


def get_st_store(request: Request):
    """Return short-term conversation memory for the customer-support agent.

    Args:
        request: Incoming API request.

    Returns:
        The agent's short-term memory store.
    """
    return get_agent(request).st_store


def get_lt_store(request: Request):
    """Return long-term customer preference and fact memory.

    Args:
        request: Incoming API request.

    Returns:
        The agent's long-term memory store.
    """
    return get_agent(request).lt_store


def get_recaller(request: Request):
    """Return the service that recalls relevant customer conversation context.

    Args:
        request: Incoming API request.

    Returns:
        The agent's memory recaller.
    """
    return get_agent(request).recaller


def get_distiller(request: Request):
    """Return the service that extracts durable facts from conversations.

    Args:
        request: Incoming API request.

    Returns:
        The agent's memory distiller.
    """
    return get_agent(request).distiller


def get_embedder(request: Request):
    """Return the configured text embedding provider.

    Args:
        request: Incoming API request.

    Returns:
        The initialized embedding provider.
    """
    return _state_attr(request, "embedder")
