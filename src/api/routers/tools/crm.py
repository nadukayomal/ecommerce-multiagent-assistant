"""REST endpoints for the e-commerce CRM tool actions."""

import asyncio
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import get_crm_tool
from src.api.schema import (
    CRMCreateReturnRequest,
    CRMCreateSupportTicketRequest,
    CRMGetOrderStatusRequest,
    CRMLookupCustomerRequest,
    CRMResponse,
    CRMSearchProductsRequest,
)


router = APIRouter(prefix="/tools/crm", tags=["Tools — CRM"])


async def _dispatch(crm: Any, action: str, params: dict[str, Any]) -> CRMResponse:
    """Run a supported CRM action without blocking the event loop."""
    started = time.perf_counter()
    result = await asyncio.to_thread(crm.dispatch, action, params)
    return CRMResponse(
        result=result,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


def _require_criteria(params: dict[str, Any], description: str) -> None:
    """Reject an underspecified lookup before calling the CRM."""
    if not any(value not in (None, "") for value in params.values()):
        raise HTTPException(status_code=422, detail=description)


@router.post("/lookup_customer", response_model=CRMResponse)
async def lookup_customer(
    req: CRMLookupCustomerRequest,
    crm=Depends(get_crm_tool),
) -> CRMResponse:
    """Find a customer by a supported identity field."""
    params = req.model_dump(exclude_none=True)
    _require_criteria(params, "Provide an email, phone, customer ID, external user ID, or name.")
    return await _dispatch(crm, "lookup_customer", params)


@router.post("/search_products", response_model=CRMResponse)
async def search_products(
    req: CRMSearchProductsRequest,
    crm=Depends(get_crm_tool),
) -> CRMResponse:
    """Search the product catalog by text, SKU, or category."""
    params = req.model_dump(exclude_none=True)
    _require_criteria(params, "Provide product text, a SKU, or a category.")
    return await _dispatch(crm, "search_products", params)


@router.post("/get_order_status", response_model=CRMResponse)
async def get_order_status(
    req: CRMGetOrderStatusRequest,
    crm=Depends(get_crm_tool),
) -> CRMResponse:
    """Retrieve order, payment, item, and shipment details."""
    params = req.model_dump(exclude_none=True)
    _require_criteria(params, "Provide an order number or order ID.")
    return await _dispatch(crm, "get_order_status", params)


@router.post("/create_support_ticket", response_model=CRMResponse)
async def create_support_ticket(
    req: CRMCreateSupportTicketRequest,
    crm=Depends(get_crm_tool),
) -> CRMResponse:
    """Create a customer-support ticket."""
    return await _dispatch(
        crm,
        "create_support_ticket",
        req.model_dump(exclude_none=True),
    )


@router.post("/create_return_request", response_model=CRMResponse)
async def create_return_request(
    req: CRMCreateReturnRequest,
    crm=Depends(get_crm_tool),
) -> CRMResponse:
    """Submit a return request for an eligible order."""
    return await _dispatch(
        crm,
        "create_return_request",
        req.model_dump(exclude_none=True),
    )
