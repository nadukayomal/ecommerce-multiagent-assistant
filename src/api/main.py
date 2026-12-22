"""FastAPI application for e-commerce customer support.

The application initializes the LangGraph support agent during startup and
exposes chat, customer-session, system-health, CRM, RAG, CAG, memory, and web
search endpoints.

Run from the repository root with ``python -m src.api.run``.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.api.middleware import install_middleware
from src.api.routers import chat as chat_router
from src.api.routers import chat_sessions as chat_sessions_router
from src.api.routers import customers as customers_router
from src.api.routers import health as health_router
from src.api.routers.tools import cag as cag_router
from src.api.routers.tools import crm as crm_router
from src.api.routers.tools import memory as memory_router
from src.api.routers.tools import rag as rag_router
from src.api.routers.tools import web as web_router


load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build shared agent services at startup and release resources on exit.

    Args:
        app: FastAPI application whose state will hold the initialized agent.

    Yields:
        Control to the running application after initialization.

    Raises:
        Exception: If the core customer-support agent cannot be initialized.
    """
    from src.agents.orchestrator import build_agent

    logger.info("Starting e-commerce customer-support API.")
    agent = await asyncio.to_thread(
        build_agent,
        enable_crm=True,
        enable_rag=True,
        enable_web=True,
    )

    app.state.agent = agent
    app.state.embedder = (
        getattr(agent.rag_tool, "embedder", None) if agent.rag_tool else None
    )
    app.state.cag_cache = (
        getattr(agent.rag_tool, "_cache", None) if agent.rag_tool else None
    )
    app.state.session_cache = {}

    logger.info(
        "Support agent initialized (CRM={}, RAG={}, web={}).",
        bool(agent.crm_tool),
        bool(agent.rag_tool),
        bool(agent.web_tool),
    )
    try:
        yield
    finally:
        logger.info("E-commerce customer-support API stopped.")


app = FastAPI(
    title="E-commerce Customer Support API",
    description=(
        "Customer-support API for product discovery, store policies, order "
        "status, returns, support tickets, and personalized conversation "
        "context. The LangGraph agent uses CRM data for live transactional "
        "information, the knowledge base for stable store guidance, and "
        "public web search only when appropriate."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://localhost:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Request-Id"],
)
install_middleware(app)

app.include_router(health_router.router)
app.include_router(customers_router.router)
app.include_router(chat_sessions_router.router)
app.include_router(chat_router.router)
app.include_router(crm_router.router)
app.include_router(rag_router.router)
app.include_router(web_router.router)
app.include_router(cag_router.router)
app.include_router(memory_router.router)


@app.get("/", tags=["System"])
async def root() -> dict[str, str]:
    """Return API metadata and documentation locations.

    Returns:
        Service name, version, and API documentation paths.
    """
    return {
        "service": "E-commerce Customer Support API",
        "version": app.version,
        "docs": "/docs",
        "redoc": "/redoc",
    }
