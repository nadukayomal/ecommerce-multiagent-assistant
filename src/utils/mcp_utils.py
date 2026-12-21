"""
Build stdio configuration for the project's e-commerce MCP servers.

The configuration is consumed by ``MultiServerMCPClient`` in the agent
orchestrator. It starts the implemented CRM, RAG, web-search, customer-memory,
and CAG cache servers from the repository root. An optional PostgreSQL MCP
server can be added when a database URL is available.

Requirements:
    - MCP Python SDK v1 for the custom FastMCP servers.
    - ``langchain-mcp-adapters`` when using ``build_agent_mcp``.
    - Node.js and ``npx`` only when the optional PostgreSQL server is enabled.
"""

import os
import sys
from typing import Any

from src.utils.config_utils import get_env


_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
_PYTHON = sys.executable


def build_mcp_server_config() -> dict[str, dict[str, Any]]:
    """Create MCP client configuration for the available project servers.

    The five custom stdio servers are always included. The optional
    PostgreSQL server is included only when a connection URL is configured.

    Args:
        None.

    Returns:
        Server configuration accepted by ``MultiServerMCPClient``.
    """
    config: dict[str, dict[str, Any]] = {
        "ecommerce-crm": {
            "command": _PYTHON,
            "args": ["-m", "src.mcp.crm_server"],
            "transport": "stdio",
            "cwd": _PROJECT_ROOT,
        },
        "ecommerce-memory": {
            "command": _PYTHON,
            "args": ["-m", "src.mcp.memory_server"],
            "transport": "stdio",
            "cwd": _PROJECT_ROOT,
        },
        "ecommerce-rag": {
            "command": _PYTHON,
            "args": ["-m", "src.mcp.rag_server"],
            "transport": "stdio",
            "cwd": _PROJECT_ROOT,
        },
        "ecommerce-web-search": {
            "command": _PYTHON,
            "args": ["-m", "src.mcp.web_server"],
            "transport": "stdio",
            "cwd": _PROJECT_ROOT,
        },
        "ecommerce-cag": {
            "command": _PYTHON,
            "args": ["-m", "src.mcp.cag_server"],
            "transport": "stdio",
            "cwd": _PROJECT_ROOT,
        },
    }

    postgres_url = get_env("SUPABASE_POSTGRES_URL") or get_env("DATABASE_URL")
    if postgres_url:
        config["postgres"] = {
            "command": "npx",
            "args": [
                "-y",
                "@modelcontextprotocol/server-postgres",
                postgres_url,
            ],
            "transport": "stdio",
        }

    return config
