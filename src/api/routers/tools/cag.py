"""REST endpoints for the e-commerce support answer cache.

The semantic CAG cache stores stable answers about store policies and product
guidance. It must not be used as the source of live customer, order, price,
payment, or inventory information. Cache writes and clearing are maintenance
operations; protect those endpoints with authentication before production use.
"""

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from src.api.deps import get_cag_cache
from src.api.schema import (
    CAGClearResponse,
    CAGGetRequest,
    CAGGetResponse,
    CAGSetRequest,
    CAGSetResponse,
    CAGStatsResponse,
)


router = APIRouter(prefix="/tools/cag", tags=["Tools — CAG"])


def _ensure_available(cag: Any) -> dict[str, Any]:
    """Return cache statistics or report an unavailable Qdrant cache.

    Args:
        cag: Configured semantic cache dependency.

    Returns:
        Cache statistics when the Qdrant-backed cache is available.

    Raises:
        HTTPException: If the cache backend is unavailable.
    """
    stats = cag.stats()
    if not stats.get("available"):
        raise HTTPException(
            status_code=503,
            detail="The support-answer cache is unavailable.",
        )
    return stats


@router.post("/get", response_model=CAGGetResponse)
async def cag_get(
    req: CAGGetRequest,
    cag=Depends(get_cag_cache),
) -> CAGGetResponse:
    """Find a cached answer for a similar store-support question.

    Args:
        req: Query to search in the semantic answer cache.
        cag: Cache injected by FastAPI.

    Returns:
        Cache match details or a cache-miss response.

    Raises:
        HTTPException: If the Qdrant cache is unavailable.
    """
    await asyncio.to_thread(_ensure_available, cag)
    hit = await asyncio.to_thread(cag.get, req.query)
    if hit is None:
        return CAGGetResponse(hit=False)
    return CAGGetResponse(
        hit=True,
        query=hit.get("query", ""),
        answer=hit.get("answer", ""),
        evidence_urls=hit.get("evidence_urls", []) or [],
        score=float(hit.get("score", 0.0)),
        ts=float(hit.get("ts", 0.0)),
    )


@router.post("/set", response_model=CAGSetResponse)
async def cag_set(
    req: CAGSetRequest,
    cag=Depends(get_cag_cache),
) -> CAGSetResponse:
    """Store a stable support answer for future semantically similar queries.

    Args:
        req: Question, verified answer, and optional evidence URLs.
        cag: Cache injected by FastAPI.

    Returns:
        Confirmation after the stored entry has been verified.

    Raises:
        HTTPException: If the cache is unavailable or the write cannot be
            confirmed.
    """
    await asyncio.to_thread(_ensure_available, cag)
    await asyncio.to_thread(
        cag.set,
        req.query,
        {"answer": req.answer, "evidence_urls": req.evidence_urls},
    )
    hit = await asyncio.to_thread(cag.get, req.query)
    if hit is None:
        logger.error("CAG cache write could not be verified for query '{}'.", req.query[:80])
        raise HTTPException(
            status_code=503,
            detail="Could not verify the support-answer cache write.",
        )
    return CAGSetResponse(cached=True, query=req.query)


@router.get("/stats", response_model=CAGStatsResponse)
async def cag_stats(cag=Depends(get_cag_cache)) -> CAGStatsResponse:
    """Return cache size, backend, threshold, and availability.

    Args:
        cag: Cache injected by FastAPI.

    Returns:
        Cache statistics, including whether the backend is available.
    """
    stats = await asyncio.to_thread(cag.stats)
    return CAGStatsResponse(stats=stats)


@router.post("/clear", response_model=CAGClearResponse)
async def cag_clear(cag=Depends(get_cag_cache)) -> CAGClearResponse:
    """Clear all cached support answers and verify the empty cache.

    This destructive maintenance operation should only be available to
    authorized operators.

    Args:
        cag: Cache injected by FastAPI.

    Returns:
        Confirmation after the empty collection has been verified.

    Raises:
        HTTPException: If the cache is unavailable or clearing fails.
    """
    await asyncio.to_thread(_ensure_available, cag)
    await asyncio.to_thread(cag.clear)
    stats = await asyncio.to_thread(_ensure_available, cag)
    if stats.get("total_cached") != 0:
        raise HTTPException(
            status_code=503,
            detail="Could not verify that the support-answer cache was cleared.",
        )
    return CAGClearResponse(cleared=True)
