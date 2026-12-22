"""Run the e-commerce customer-support FastAPI application.

Start from the repository root with ``python -m src.api.run``. Configure
``API_HOST``, ``API_PORT``, and ``API_RELOAD`` in the environment as needed.
"""

import os

import uvicorn


def main() -> None:
    """Start Uvicorn with environment-configured host, port, and reload.

    Returns:
        None.
    """
    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    reload_enabled = os.getenv("API_RELOAD", "false").strip().lower() == "true"

    uvicorn.run(
        "src.api.main:app",
        host=host,
        port=port,
        reload=reload_enabled,
        log_level=os.getenv("API_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
