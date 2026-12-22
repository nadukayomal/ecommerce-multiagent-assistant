"""Liveness, readiness, and configuration endpoints for the support API."""

import asyncio
from typing import Callable

from fastapi import APIRouter, Request
from loguru import logger
from sqlalchemy import text

from src.api.schema import (
    ConfigResponse,
    HealthResponse,
    ReadinessCheck,
    ReadinessResponse,
)
from src.infrastructure.db.qdrant_client import get_qdrant_client
from src.infrastructure.db.sql_client import get_session
from src.utils.config_utils import get_model, get_rag_config


router = APIRouter(tags=["System"])


def _check_database() -> None:
    """Run a lightweight query against the configured Supabase database.

    Raises:
        Exception: If a database connection or query fails.
    """
    session = get_session()
    try:
        session.execute(text("SELECT 1"))
    finally:
        session.close()


def _check_qdrant() -> None:
    """Verify that the configured Qdrant service responds to a request.

    Raises:
        Exception: If Qdrant cannot be initialized or queried.
    """
    get_qdrant_client().get_collections()


async def _run_check(name: str, check: Callable[[], None]) -> ReadinessCheck:
    """Run a blocking dependency check without blocking the API event loop.

    Args:
        name: Dependency name to include in the health response.
        check: Synchronous zero-argument health-check function.

    Returns:
        A successful check result or a failed result with a short detail.
    """
    try:
        await asyncio.to_thread(check)
        return ReadinessCheck(name=name, ok=True)
    except Exception as exc:
        logger.warning("Readiness check '{}' failed: {}", name, exc)
        return ReadinessCheck(
            name=name,
            ok=False,
            detail=f"{type(exc).__name__}: {str(exc)[:160]}",
        )


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Report whether the API process has initialized its support agent.

    Args:
        request: Incoming health-check request.

    Returns:
        ``ok`` when the customer-support agent is present; otherwise
        ``starting``.
    """
    agent = getattr(request.app.state, "agent", None)
    return HealthResponse(status="ok" if agent is not None else "starting")


@router.get("/ready", response_model=ReadinessResponse)
async def ready(request: Request) -> ReadinessResponse:
    """Check whether the core support services are ready to handle requests.

    Args:
        request: Incoming readiness-check request.

    Returns:
        Overall readiness and per-service results for the agent, Supabase,
        Qdrant, and CRM/knowledge/web tools.
    """
    agent = getattr(request.app.state, "agent", None)
    if agent is None:
        return ReadinessResponse(
            ready=False,
            checks=[
                ReadinessCheck(
                    name="agent",
                    ok=False,
                    detail="Customer-support agent is not initialized.",
                )
            ],
        )

    enabled_tools = {
        "crm": bool(agent.crm_tool),
        "knowledge_base": bool(agent.rag_tool),
        "web_search": bool(agent.web_tool),
    }
    tool_count = sum(enabled_tools.values())
    supabase_check, qdrant_check = await asyncio.gather(
        _run_check("supabase", _check_database),
        _run_check("qdrant", _check_qdrant),
    )
    checks = [
        ReadinessCheck(name="agent", ok=True),
        supabase_check,
        qdrant_check,
        ReadinessCheck(
            name="support_tools",
            ok=enabled_tools["crm"] or enabled_tools["knowledge_base"],
            detail=", ".join(
                f"{name}={'enabled' if enabled else 'disabled'}"
                for name, enabled in enabled_tools.items()
            )
            + f" ({tool_count}/3 enabled)",
        ),
    ]
    return ReadinessResponse(
        ready=all(check.ok for check in checks),
        checks=checks,
    )


@router.get("/config", response_model=ConfigResponse)
async def config(request: Request) -> ConfigResponse:
    """Report configured model names and enabled support tools.

    Args:
        request: Incoming configuration request.

    Returns:
        Public model/provider configuration and tool availability. Secret
        values such as API keys and database URLs are never included.
    """
    model_config = get_model()
    rag_config = get_rag_config()
    chat_config = model_config.get("chat", {})
    router_config = model_config.get("router", {})
    extractor_config = model_config.get("extractor", {})
    embedding_config = rag_config.get("rag", {}).get("embedding", {})
    agent = getattr(request.app.state, "agent", None)

    return ConfigResponse(
        chat_model=str(chat_config.get("model") or "unconfigured"),
        router_model=str(router_config.get("model") or "unconfigured"),
        extractor_model=str(extractor_config.get("model") or "unconfigured"),
        embedding_model=str(embedding_config.get("model") or "unconfigured"),
        provider=str(chat_config.get("provider") or "unconfigured"),
        tools_enabled={
            "crm": bool(agent and agent.crm_tool),
            "rag": bool(agent and agent.rag_tool),
            "web_search": bool(agent and agent.web_tool),
        },
    )
