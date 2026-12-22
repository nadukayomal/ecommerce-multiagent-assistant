"""Customer profile endpoints for the e-commerce support API.

Workflow:
    1. Look up a customer using one unique CRM identifier.
    2. Register a profile after the application's identity-verification step.
    3. Retrieve a customer's profile by CRM customer ID.
    4. Update editable contact fields and invalidate cached customer context.

These endpoints do not authenticate users. The API must be protected by the
application's authentication and authorization layer before being exposed to
customers; profile data must only be returned to an authorized owner or agent.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from loguru import logger
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.api.schema import (
    CustomerLookupRequest,
    CustomerRegisterRequest,
    CustomerResponse,
    CustomerUpdateRequest,
)
from src.infrastructure.db.crm_models import Customer
from src.infrastructure.db.sql_client import get_session


router = APIRouter(prefix="/customers", tags=["Customers"])


def _customer_session() -> Session:
    """Create a short-lived database session for customer CRM operations.

    Returns:
        A SQLAlchemy session connected to the configured CRM database.
    """
    return get_session()


def _to_response(customer: Customer) -> CustomerResponse:
    """Convert a CRM customer row to the public profile response.

    Args:
        customer: Customer record loaded from the CRM database.

    Returns:
        A response containing supported customer profile fields.
    """
    def _timestamp(value: Optional[datetime]) -> int:
        if value is None:
            return 0
        return int(value.timestamp())

    return CustomerResponse(
        customer_id=customer.customer_id,
        full_name=customer.full_name,
        email=customer.email,
        phone=customer.phone,
        status=customer.status,
        created_at=_timestamp(customer.created_at),
        updated_at=_timestamp(customer.updated_at),
    )


def _find_customer(criteria: CustomerLookupRequest) -> Optional[Customer]:
    """Find a customer by its selected unique profile identifier.

    Args:
        criteria: Request containing exactly one lookup identifier.

    Returns:
        The matching customer, or ``None`` when no record is found.
    """
    session = _customer_session()
    try:
        query = session.query(Customer)
        if criteria.customer_id:
            query = query.filter(Customer.customer_id == criteria.customer_id.strip())
        elif criteria.external_user_id:
            query = query.filter(
                Customer.external_user_id == criteria.external_user_id.strip()
            )
        elif criteria.email:
            query = query.filter(Customer.email.ilike(criteria.email.strip()))
        elif criteria.phone:
            query = query.filter(Customer.phone == criteria.phone.strip())
        return query.first()
    finally:
        session.close()


def _find_customer_by_id(customer_id: str) -> Optional[Customer]:
    """Fetch one CRM customer by its internal ID.

    Args:
        customer_id: Internal customer identifier.

    Returns:
        The customer record, or ``None`` when it does not exist.
    """
    session = _customer_session()
    try:
        return session.get(Customer, customer_id)
    finally:
        session.close()


@router.post("/lookup", response_model=CustomerResponse)
async def lookup_customer(req: CustomerLookupRequest) -> CustomerResponse:
    """Look up a customer by CRM ID, external ID, email, or phone.

    Args:
        req: Request containing exactly one customer identifier.

    Returns:
        The matching CRM customer profile.

    Raises:
        HTTPException: If the identifier is invalid or no customer exists.
    """
    supplied = [
        value
        for value in (
            req.customer_id,
            req.external_user_id,
            req.email,
            req.phone,
        )
        if value and value.strip()
    ]
    if len(supplied) != 1:
        raise HTTPException(
            status_code=422,
            detail="Supply exactly one of customer_id, external_user_id, email, or phone.",
        )

    customer = await asyncio.to_thread(_find_customer, req)
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found.")
    return _to_response(customer)


@router.post("/register", response_model=CustomerResponse, status_code=201)
async def register_customer(req: CustomerRegisterRequest) -> CustomerResponse:
    """Create a customer profile after identity verification by the caller.

    Args:
        req: Verified profile details for the new customer.

    Returns:
        The created customer profile.

    Raises:
        HTTPException: If the email or external identity already exists, or
            if the database cannot create the profile.
    """
    def _insert_customer() -> Customer:
        session = _customer_session()
        customer = Customer(
            customer_id=f"cus_{uuid.uuid4().hex[:12]}",
            external_user_id=(req.external_user_id or "").strip() or None,
            full_name=req.full_name.strip(),
            email=req.email.strip().lower(),
            phone=req.phone.strip() if req.phone else None,
        )
        try:
            session.add(customer)
            session.commit()
            session.refresh(customer)
            return customer
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    try:
        customer = await asyncio.to_thread(_insert_customer)
    except IntegrityError as exc:
        logger.info("Customer registration conflict: {}", exc.orig)
        raise HTTPException(
            status_code=409,
            detail="A customer profile already uses that email or external user ID.",
        ) from exc
    except Exception as exc:
        logger.exception("Customer registration failed.")
        raise HTTPException(
            status_code=500,
            detail="Could not create customer profile.",
        ) from exc
    return _to_response(customer)


@router.get("/{customer_id}", response_model=CustomerResponse)
async def get_customer(customer_id: str) -> CustomerResponse:
    """Retrieve a customer profile by its internal CRM ID.

    Args:
        customer_id: Internal CRM customer identifier.

    Returns:
        The matching customer profile.

    Raises:
        HTTPException: If the customer does not exist.
    """
    customer = await asyncio.to_thread(_find_customer_by_id, customer_id)
    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found.")
    return _to_response(customer)


@router.put("/{customer_id}", response_model=CustomerResponse)
async def update_customer(
    customer_id: str,
    req: CustomerUpdateRequest,
    request: Request,
) -> CustomerResponse:
    """Update a customer's name or contact details.

    Args:
        customer_id: Internal CRM customer identifier.
        req: Optional editable profile values.
        request: API request used to access the optional session cache.

    Returns:
        The updated customer profile.

    Raises:
        HTTPException: If the customer is missing, values conflict with
            another profile, or a database error occurs.
    """
    def _update_customer() -> Optional[Customer]:
        session = _customer_session()
        try:
            customer = session.get(Customer, customer_id)
            if customer is None:
                return None
            if req.full_name is not None:
                customer.full_name = req.full_name.strip()
            if req.email is not None:
                customer.email = req.email.strip().lower()
            if req.phone is not None:
                customer.phone = req.phone.strip() or None
            session.commit()
            session.refresh(customer)
            return customer
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    try:
        customer = await asyncio.to_thread(_update_customer)
    except IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail="A customer profile already uses that email address.",
        ) from exc
    except Exception as exc:
        logger.exception("Customer profile update failed for {}.", customer_id)
        raise HTTPException(
            status_code=500,
            detail="Could not update customer profile.",
        ) from exc

    if customer is None:
        raise HTTPException(status_code=404, detail="Customer not found.")

    cache = getattr(request.app.state, "session_cache", None)
    if isinstance(cache, dict):
        for key in list(cache):
            if isinstance(key, tuple) and key and key[0] == customer_id:
                cache.pop(key, None)

    return _to_response(customer)
