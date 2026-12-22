"""
HTTP request middleware for the e-commerce customer-support API.

Requests receive a correlation ID and response-time header. Unhandled
application errors are logged and returned as a generic JSON response so
internal exception details are not exposed to customers.
"""

import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request tracing headers to every API response.

    The request ID is also saved on ``request.state`` for use by endpoint
    logging and the API's error handler.
    """

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
        ) -> Response:
        """
        Pass a request to the API and annotate its response.

        Args:
            request: Incoming customer-support API request.
            call_next: Callable that invokes the next middleware or endpoint.

        Returns:
            The response with ``X-Request-Id`` and ``X-Latency-Ms`` headers.
        """
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = req_id

        start = time.perf_counter()
        response = await call_next(request)
        latency_ms = int((time.perf_counter() - start) * 1000)

        response.headers["x-request-id"] = req_id
        response.headers["x-latency-ms"] = str(latency_ms)
        return response


def install_middleware(app: FastAPI) -> None:
    """
    Install request tracing and safe error handling on the API.

    Args:
        app: E-commerce customer-support FastAPI application.

    Returns:
        None.
    """
    app.add_middleware(RequestContextMiddleware)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        """
        Log an unexpected API error and return a generic JSON response.

        Args:
            request: Request being processed when the error occurred.
            exc: Unexpected exception raised while handling the request.

        Returns:
            A generic HTTP 500 response with the request ID for correlation.
        """
        req_id = getattr(request.state, "request_id", None)
        logger.exception(
            "Unhandled customer-support API error on {} {} [request_id={}]",
            request.method,
            request.url.path,
            req_id,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": req_id},
            headers={"x-request-id": req_id or ""},
        )
