"""REST endpoints for short-term and semantic customer memory."""

import asyncio
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger

from src.api.deps import get_distiller, get_lt_store, get_st_store
from src.api.schema import (
    FactItem,
    MemoryDistillRequest,
    MemoryDistillResponse,
    MemoryFactsResponse,
    MemoryRecallRequest,
    MemoryRecallResponse,
    MemoryStoreFactRequest,
    MemoryStoreFactResponse,
    TurnItem,
)
from src.memory.memory_ops import LT_SIM_THRESHOLD
from src.memory.memory_schemas import MemoryFact


router = APIRouter(prefix="/tools/memory", tags=["Tools — Memory"])


def _fact_to_item(fact: MemoryFact) -> FactItem:
    """Convert a stored customer fact to the API response schema."""
    return FactItem(
        id=fact.id,
        text=fact.text,
        tags=fact.tags or [],
        score=float(fact.score),
    )


def _turn_to_item(turn) -> TurnItem:
    """Convert a short-term memory turn using its actual ``created_at`` field."""
    role = getattr(turn, "role", "user")
    if role not in {"user", "assistant", "system", "tool"}:
        role = "user"
    return TurnItem(
        role=role,
        content=str(getattr(turn, "content", "")),
        ts=float(getattr(turn, "created_at", 0.0) or 0.0),
    )


@router.post("/recall", response_model=MemoryRecallResponse)
async def recall(
    req: MemoryRecallRequest,
    st_store=Depends(get_st_store),
    lt_store=Depends(get_lt_store),
) -> MemoryRecallResponse:
    """Retrieve recent turns and semantically related customer facts."""
    st_turns, lt_facts = await asyncio.gather(
        asyncio.to_thread(st_store.recent, req.user_id, req.session_id, 6),
        asyncio.to_thread(
            lt_store.query,
            customer_id=req.user_id,
            query_text=req.query,
            k=5,
            threshold=LT_SIM_THRESHOLD,
        ),
    )
    return MemoryRecallResponse(
        st_turns=[_turn_to_item(turn) for turn in (st_turns or [])],
        lt_facts=[_fact_to_item(fact) for fact in (lt_facts or [])],
    )


@router.get("/facts/{user_id}", response_model=MemoryFactsResponse)
async def list_facts(
    user_id: str,
    lt_store=Depends(get_lt_store),
) -> MemoryFactsResponse:
    """List non-deleted semantic facts for a customer."""
    facts = await asyncio.to_thread(lt_store.get_all_facts, user_id)
    items = [_fact_to_item(fact) for fact in (facts or [])]
    return MemoryFactsResponse(user_id=user_id, fact_count=len(items), facts=items)


@router.post("/store_fact", response_model=MemoryStoreFactResponse)
async def store_fact(
    req: MemoryStoreFactRequest,
    lt_store=Depends(get_lt_store),
) -> MemoryStoreFactResponse:
    """Store a durable customer fact without running the LLM distiller."""
    now = time.time()
    fact = MemoryFact(
        id=str(uuid.uuid4()),
        user_id=req.user_id,
        customer_id=req.user_id,
        text=req.text,
        score=0.5,
        tags=req.tags,
        created_at=now,
        last_used_at=now,
    )
    await asyncio.to_thread(lt_store.upsert, [fact])
    return MemoryStoreFactResponse(stored=True, fact_id=fact.id)


@router.post("/distill", response_model=MemoryDistillResponse)
async def distill(
    req: MemoryDistillRequest,
    st_store=Depends(get_st_store),
    distiller=Depends(get_distiller),
) -> MemoryDistillResponse:
    """Run the configured fact-extraction policy on recent session turns."""
    recent = await asyncio.to_thread(
        st_store.recent,
        req.user_id,
        req.session_id,
        10,
    )
    if not recent or not await asyncio.to_thread(distiller.should_distill, recent):
        return MemoryDistillResponse(triggered=False, distilled_count=0)

    try:
        facts = await asyncio.to_thread(distiller.distill, req.user_id, recent)
    except Exception as exc:
        logger.exception("Customer memory distillation failed.")
        raise HTTPException(
            status_code=500,
            detail="Customer memory could not be distilled.",
        ) from exc
    return MemoryDistillResponse(
        triggered=True,
        distilled_count=len(facts or []),
    )
