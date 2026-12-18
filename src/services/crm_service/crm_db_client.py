"""Read-only SQLAlchemy query client for the e-commerce CRM database.

What happens in this file:
    Implements ``CRMDatabaseClient`` and its module-level singleton accessor
    ``get_crm_client()`` over the 10 e-commerce CRM tables defined in
    ``src.infrastructure.db.crm_models`` (``customers``, ``categories``,
    ``products``, ``orders``, ``order_items``, ``payments``, ``shipments``,
    ``support_tickets``, ``ticket_messages``, and ``return_requests``).

    Core behaviors:
    1. Engine & Session Isolation: Initializes ``self.engine`` via
       ``get_sql_engine()`` from ``src.infrastructure.db.sql_client`` and opens
       a fresh SQLAlchemy ``Session`` per method inside ``try / except / finally``
       so connections are always closed and callers receive safe defaults
       (``[]`` or ``None``) if a query fails.
    2. Identity Mapping (``external_user_id`` -> ``customer_id``): Bridges the
       chat/memory layer's ``user_id`` to the CRM schema's internal
       ``customer_id`` primary key by filtering on
       ``Customer.external_user_id == user_id``.
    3. Multi-Table ORM Joins + Time-Window Filtering: Joins related tables
       (using ``outerjoin`` / eager loading for nullable foreign keys such as
       ``Product.category_id``, ``SupportTicket.order_id``, and
       ``ReturnRequest.order_item_id``), applies UTC date-window and status
       filters, and converts ORM entities into plain nested Python dicts before
       ``session.close()`` to prevent ``DetachedInstanceError``.
    4. Point & Admin Lookups: Provides single-record lookups (``get_customer``,
       ``get_order``) and administrative inspection (``list_all_orders``).

Why this file exists:
    It encapsulates relational CRM read queries, join paths, and detached-safe
    serialization inside the service layer below API endpoints, analytics, and
    agent services. Write/action workflows (creating support tickets, filing
    return requests, and formatting LLM-ready text summaries) remain in
    ``src/agents/tools/crm_tool.py``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, TypeVar

from loguru import logger
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, joinedload, selectinload, sessionmaker

from src.infrastructure.db.crm_models import (
    Category,
    Customer,
    Order,
    OrderItem,
    Payment,
    Product,
    ReturnRequest,
    Shipment,
    SupportTicket,
    TicketMessage,
)
from src.infrastructure.db.sql_client import get_sql_engine

T = TypeVar("T")

_crm_client: Optional["CRMDatabaseClient"] = None


def _dt_to_iso(value: Optional[datetime]) -> Optional[str]:
    """Convert an optional datetime into an ISO-8601 string for safe serialization.

    Reason:
        ORM ``DateTime`` columns are converted to ISO strings inside the active
        session so returned dictionaries are JSON-serializable and decoupled from
        SQLAlchemy model instances.

    Args:
        value: Datetime object or ``None``.

    Returns:
        ISO-8601 formatted timestamp string, or ``None`` if input is ``None``.
    """
    return value.isoformat() if value is not None else None


def _decimal_to_float(value: Optional[Decimal]) -> Optional[float]:
    """Convert an optional ``Decimal`` column value into a JSON-safe ``float``.

    Reason:
        PostgreSQL ``NUMERIC(12, 2)`` columns map to Python ``Decimal`` objects
        which are not natively JSON-serializable in standard API responses.

    Args:
        value: Numeric/Decimal value or ``None``.

    Returns:
        Float representation of ``value``, or ``None`` when ``value`` is ``None``.
    """
    return float(value) if value is not None else None


def _serialize_customer(customer: Customer) -> Dict[str, Any]:
    """Serialize a ``Customer`` ORM instance into a plain Python dictionary.

    Reason:
        Detaches customer attributes from the SQLAlchemy session before
        ``session.close()`` so downstream callers never hit
        ``DetachedInstanceError``.

    Args:
        customer: Loaded ``Customer`` ORM instance.

    Returns:
        Dictionary containing customer identity, contact details, status,
        metadata, and ISO timestamps.
    """
    return {
        "customer_id": customer.customer_id,
        "external_user_id": customer.external_user_id,
        "full_name": customer.full_name,
        "email": customer.email,
        "phone": customer.phone,
        "status": customer.status,
        "metadata": dict(customer.metadata_json or {}),
        "created_at": _dt_to_iso(customer.created_at),
        "updated_at": _dt_to_iso(customer.updated_at),
    }


def _serialize_category(category: Optional[Category]) -> Optional[Dict[str, Any]]:
    """Serialize an optional ``Category`` ORM instance into a dictionary.

    Reason:
        Product categories are nullable (``Product.category_id`` can be
        ``NULL``), so serialization handles missing categories uniformly.

    Args:
        category: Loaded ``Category`` ORM instance or ``None``.

    Returns:
        Serialized category dictionary, or ``None`` when ``category`` is absent.
    """
    if category is None:
        return None
    return {
        "category_id": category.category_id,
        "parent_category_id": category.parent_category_id,
        "name": category.name,
        "description": category.description,
        "active": category.active,
        "created_at": _dt_to_iso(category.created_at),
        "updated_at": _dt_to_iso(category.updated_at),
    }


def _serialize_product(product: Product) -> Dict[str, Any]:
    """Serialize a ``Product`` ORM instance and its optional ``Category``.

    Reason:
        Produces a self-contained product payload with resolved category details
        and float pricing before the session closes.

    Args:
        product: Loaded ``Product`` ORM instance.

    Returns:
        Dictionary with product catalog fields, stock, attributes, and nested
        ``category`` metadata (or ``None``).
    """
    return {
        "product_id": product.product_id,
        "category_id": product.category_id,
        "sku": product.sku,
        "name": product.name,
        "description": product.description,
        "price": _decimal_to_float(product.price),
        "currency": product.currency,
        "stock_quantity": product.stock_quantity,
        "status": product.status,
        "attributes": dict(product.attributes or {}),
        "category": _serialize_category(product.category),
        "created_at": _dt_to_iso(product.created_at),
        "updated_at": _dt_to_iso(product.updated_at),
    }


def _serialize_order_item(item: OrderItem) -> Dict[str, Any]:
    """Serialize an ``OrderItem`` ORM instance into a dictionary.

    Reason:
        Captures line-item quantities, prices, and snapshots safely inside the
        active session.

    Args:
        item: Loaded ``OrderItem`` ORM instance.

    Returns:
        Dictionary representing a single purchased line item.
    """
    return {
        "order_item_id": item.order_item_id,
        "order_id": item.order_id,
        "product_id": item.product_id,
        "product_name": item.product_name,
        "sku": item.sku,
        "quantity": item.quantity,
        "unit_price": _decimal_to_float(item.unit_price),
        "line_total": _decimal_to_float(item.line_total),
        "product_snapshot": dict(item.product_snapshot or {}),
        "category_name": (
            item.product.category.name
            if item.product is not None and item.product.category is not None
            else None
        ),
        "created_at": _dt_to_iso(item.created_at),
    }


def _serialize_payment(payment: Payment) -> Dict[str, Any]:
    """Serialize a ``Payment`` ORM instance into a dictionary.

    Reason:
        Exposes payment provider, method, status, and amount as JSON-safe
        primitives.

    Args:
        payment: Loaded ``Payment`` ORM instance.

    Returns:
        Dictionary representing an order payment transaction.
    """
    return {
        "payment_id": payment.payment_id,
        "order_id": payment.order_id,
        "provider": payment.provider,
        "provider_transaction_id": payment.provider_transaction_id,
        "method": payment.method,
        "status": payment.status,
        "amount": _decimal_to_float(payment.amount),
        "currency": payment.currency,
        "paid_at": _dt_to_iso(payment.paid_at),
        "metadata": dict(payment.metadata_json or {}),
        "created_at": _dt_to_iso(payment.created_at),
        "updated_at": _dt_to_iso(payment.updated_at),
    }


def _serialize_shipment(shipment: Shipment) -> Dict[str, Any]:
    """Serialize a ``Shipment`` ORM instance into a dictionary.

    Reason:
        Converts fulfillment and tracking timestamps into detached-safe
        primitives.

    Args:
        shipment: Loaded ``Shipment`` ORM instance.

    Returns:
        Dictionary representing shipment carrier, tracking, and delivery state.
    """
    return {
        "shipment_id": shipment.shipment_id,
        "order_id": shipment.order_id,
        "carrier": shipment.carrier,
        "tracking_number": shipment.tracking_number,
        "status": shipment.status,
        "shipped_at": _dt_to_iso(shipment.shipped_at),
        "estimated_delivery_at": _dt_to_iso(shipment.estimated_delivery_at),
        "delivered_at": _dt_to_iso(shipment.delivered_at),
        "tracking_url": shipment.tracking_url,
        "delivery_address": shipment.delivery_address,
        "metadata": dict(shipment.metadata_json or {}),
        "created_at": _dt_to_iso(shipment.created_at),
        "updated_at": _dt_to_iso(shipment.updated_at),
    }


def _serialize_order(
    order: Order,
    include_relations: bool = True,
) -> Dict[str, Any]:
    """Serialize an ``Order`` ORM instance and optionally its related records.

    Reason:
        Calling this inside the open SQLAlchemy session ensures nested
        ``customer``, ``items``, ``payments``, and ``shipments`` collections are
        materialized into plain dicts before ``session.close()``.

    Args:
        order: Loaded ``Order`` ORM instance.
        include_relations: When ``True``, includes nested ``customer``,
            ``items``, ``payments``, and ``shipments`` data.

    Returns:
        Nested dictionary representation of the order.
    """
    payload: Dict[str, Any] = {
        "order_id": order.order_id,
        "customer_id": order.customer_id,
        "order_number": order.order_number,
        "status": order.status,
        "subtotal": _decimal_to_float(order.subtotal),
        "shipping_fee": _decimal_to_float(order.shipping_fee),
        "discount": _decimal_to_float(order.discount),
        "total_amount": _decimal_to_float(order.total_amount),
        "currency": order.currency,
        "shipping_address": order.shipping_address,
        "billing_address": order.billing_address,
        "notes": order.notes,
        "ordered_at": _dt_to_iso(order.ordered_at),
        "created_at": _dt_to_iso(order.created_at),
        "updated_at": _dt_to_iso(order.updated_at),
    }
    if include_relations:
        payload["customer"] = (
            _serialize_customer(order.customer) if order.customer is not None else None
        )
        payload["items"] = [_serialize_order_item(item) for item in (order.items or [])]
        payload["payments"] = [
            _serialize_payment(payment) for payment in (order.payments or [])
        ]
        payload["shipments"] = [
            _serialize_shipment(shipment) for shipment in (order.shipments or [])
        ]
    return payload


def _serialize_ticket_message(message: TicketMessage) -> Dict[str, Any]:
    """Serialize a ``TicketMessage`` ORM instance into a dictionary.

    Reason:
        Detaches ticket thread messages so conversation histories can be read
        after session cleanup.

    Args:
        message: Loaded ``TicketMessage`` ORM instance.

    Returns:
        Dictionary containing sender metadata, message body, and timestamp.
    """
    return {
        "message_id": message.message_id,
        "ticket_id": message.ticket_id,
        "sender_type": message.sender_type,
        "sender_id": message.sender_id,
        "content": message.content,
        "attachments": list(message.attachments or []),
        "is_internal": message.is_internal,
        "created_at": _dt_to_iso(message.created_at),
    }


def _serialize_support_ticket(
    ticket: SupportTicket,
    include_messages: bool = True,
) -> Dict[str, Any]:
    """Serialize a ``SupportTicket`` ORM instance and optional related records.

    Reason:
        Handles nullable ``ticket.order`` relationships and materializes message
        threads while the database session is still open.

    Args:
        ticket: Loaded ``SupportTicket`` ORM instance.
        include_messages: When ``True``, includes ordered ``messages``.

    Returns:
        Dictionary containing ticket details, customer info, optional order
        summary, and optionally thread messages.
    """
    payload: Dict[str, Any] = {
        "ticket_id": ticket.ticket_id,
        "customer_id": ticket.customer_id,
        "order_id": ticket.order_id,
        "subject": ticket.subject,
        "description": ticket.description,
        "category": ticket.category,
        "priority": ticket.priority,
        "status": ticket.status,
        "assigned_to": ticket.assigned_to,
        "source": ticket.source,
        "created_at": _dt_to_iso(ticket.created_at),
        "updated_at": _dt_to_iso(ticket.updated_at),
        "resolved_at": _dt_to_iso(ticket.resolved_at),
        "customer": (
            _serialize_customer(ticket.customer)
            if ticket.customer is not None
            else None
        ),
        "order": (
            _serialize_order(ticket.order, include_relations=False)
            if ticket.order is not None
            else None
        ),
    }
    if include_messages:
        ordered_messages = sorted(
            ticket.messages or [],
            key=lambda msg: msg.created_at or datetime.min.replace(tzinfo=timezone.utc),
        )
        payload["messages"] = [
            _serialize_ticket_message(msg) for msg in ordered_messages
        ]
    return payload


def _serialize_return_request(ret: ReturnRequest) -> Dict[str, Any]:
    """Serialize a ``ReturnRequest`` ORM instance into a dictionary.

    Reason:
        Resolves customer, order, and nullable ``order_item`` relations into a
        detached-safe dictionary payload.

    Args:
        ret: Loaded ``ReturnRequest`` ORM instance.

    Returns:
        Dictionary containing return/refund state and linked order context.
    """
    return {
        "return_id": ret.return_id,
        "customer_id": ret.customer_id,
        "order_id": ret.order_id,
        "order_item_id": ret.order_item_id,
        "reason": ret.reason,
        "description": ret.description,
        "quantity": ret.quantity,
        "status": ret.status,
        "resolution": ret.resolution,
        "refund_amount": _decimal_to_float(ret.refund_amount),
        "requested_at": _dt_to_iso(ret.requested_at),
        "resolved_at": _dt_to_iso(ret.resolved_at),
        "created_at": _dt_to_iso(ret.created_at),
        "updated_at": _dt_to_iso(ret.updated_at),
        "customer": (
            _serialize_customer(ret.customer) if ret.customer is not None else None
        ),
        "order": (
            _serialize_order(ret.order, include_relations=False)
            if ret.order is not None
            else None
        ),
        "order_item": (
            _serialize_order_item(ret.order_item)
            if ret.order_item is not None
            else None
        ),
    }


class CRMDatabaseClient:
    """Read-only SQLAlchemy query client for e-commerce CRM records.

    Reason:
        Provides isolated, exception-safe database reads with consistent
        ``external_user_id`` -> ``customer_id`` resolution and detached-safe
        dictionary serialization for downstream services.
    """

    def __init__(self, engine: Optional[Engine] = None) -> None:
        """Initialize the CRM database client with a SQLAlchemy engine.

        Reason:
            Shares the application's pooled engine from ``get_sql_engine()`` by
            default while allowing an explicit engine to be injected for tests.

        Args:
            engine: Optional SQLAlchemy ``Engine`` override. Defaults to
                ``get_sql_engine()``.

        Returns:
            None.
        """
        self.engine: Engine = engine if engine is not None else get_sql_engine()
        self._session_factory = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
        )

    def _run_read(
        self,
        operation_name: str,
        default: T,
        query_fn: Callable[[Session], T],
    ) -> T:
        """Execute a read-only database callback inside an isolated session.

        Reason:
            Centralizes ``Session`` lifecycle management (``try / except /
            finally: session.close()``) and safe-default fallback behavior so
            every query method guarantees connection cleanup.

        Args:
            operation_name: Human-readable label included in error logs.
            default: Safe fallback value (e.g., ``[]`` or ``None``) returned if
                the query raises an exception.
            query_fn: Callable accepting an open SQLAlchemy ``Session`` and
                returning serialized Python objects.

        Returns:
            Result produced by ``query_fn``, or ``default`` on failure.
        """
        session = self._session_factory()
        try:
            return query_fn(session)
        except Exception as exc:
            logger.error("CRMDatabaseClient.{} failed: {}", operation_name, exc)
            return default
        finally:
            session.close()

    def get_customer_by_user_id(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Look up a customer record using the chat/memory ``external_user_id``.

        Reason:
            The chat and memory layers identify users by an application or
            channel ``user_id``, whereas the CRM schema keys records by internal
            ``customer_id``. Filtering on ``Customer.external_user_id`` bridges
            both systems.

        Args:
            user_id: External application/channel user identifier.

        Returns:
            Serialized customer dictionary if found, otherwise ``None``.
        """
        if not user_id or not user_id.strip():
            return None

        def _query(session: Session) -> Optional[Dict[str, Any]]:
            customer = (
                session.query(Customer)
                .filter(Customer.external_user_id == user_id.strip())
                .first()
            )
            return _serialize_customer(customer) if customer is not None else None

        return self._run_read("get_customer_by_user_id", None, _query)

    def get_customer(self, customer_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single customer profile by internal primary key.

        Reason:
            Supports direct point lookups when a caller already holds a
            ``customer_id``.

        Args:
            customer_id: Internal CRM customer primary key.

        Returns:
            Serialized customer dictionary if found, otherwise ``None``.
        """
        if not customer_id or not customer_id.strip():
            return None

        def _query(session: Session) -> Optional[Dict[str, Any]]:
            customer = session.get(Customer, customer_id.strip())
            return _serialize_customer(customer) if customer is not None else None

        return self._run_read("get_customer", None, _query)

    def load_orders(
        self,
        user_id: str,
        days_back: int = 30,
        status_filter: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Load recent orders for an external user with joined CRM relations.

        Reason:
            Bridges ``external_user_id`` -> ``customer_id`` via an inner join on
            ``Customer``, applies a UTC look-back window over ``Order.ordered_at``
            plus optional status filtering, and eagerly loads line items
            (including nullable product/category links), payments, and shipments
            before serializing to nested dictionaries.

        Args:
            user_id: External user ID mapped to ``Customer.external_user_id``.
            days_back: Number of days in the past (from current UTC time) to
                include. Defaults to ``30``.
            status_filter: Optional list of order statuses to include (case-
                insensitive, e.g., ``["SHIPPED", "DELIVERED"]``).

        Returns:
            List of nested order dictionaries sorted descending by
            ``ordered_at`` (most recent first), or ``[]`` on none/error.
        """
        if not user_id or not user_id.strip() or days_back < 0:
            return []

        normalized_statuses = (
            [status.strip().upper() for status in status_filter if status.strip()]
            if status_filter
            else None
        )

        def _query(session: Session) -> List[Dict[str, Any]]:
            now = datetime.now(timezone.utc)
            cutoff = now - timedelta(days=days_back)

            query = (
                session.query(Order)
                .join(Customer, Order.customer_id == Customer.customer_id)
                .outerjoin(OrderItem, Order.order_id == OrderItem.order_id)
                .outerjoin(Product, OrderItem.product_id == Product.product_id)
                .outerjoin(Category, Product.category_id == Category.category_id)
                .outerjoin(Payment, Order.order_id == Payment.order_id)
                .outerjoin(Shipment, Order.order_id == Shipment.order_id)
                .options(
                    joinedload(Order.customer),
                    selectinload(Order.items)
                    .joinedload(OrderItem.product)
                    .joinedload(Product.category),
                    selectinload(Order.payments),
                    selectinload(Order.shipments),
                )
                .filter(
                    Customer.external_user_id == user_id.strip(),
                    Order.ordered_at >= cutoff,
                    Order.ordered_at <= now,
                )
                .distinct()
            )

            if normalized_statuses:
                query = query.filter(Order.status.in_(normalized_statuses))

            orders = query.order_by(Order.ordered_at.desc()).all()
            return [_serialize_order(order, include_relations=True) for order in orders]

        return self._run_read("load_orders", [], _query)

    def get_order(
        self,
        order_id: Optional[str] = None,
        order_number: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Fetch a single order by ``order_id`` or human-readable ``order_number``.

        Reason:
            Provides a point lookup with full relation hydration (customer,
            items, payments, shipments) for order detail views and verification.

        Args:
            order_id: Internal primary key of the order.
            order_number: Unique storefront order number (matched
                case-insensitively).

        Returns:
            Nested order dictionary if found, otherwise ``None``.
        """
        if not (order_id and order_id.strip()) and not (
            order_number and order_number.strip()
        ):
            return None

        def _query(session: Session) -> Optional[Dict[str, Any]]:
            query = session.query(Order).options(
                joinedload(Order.customer),
                selectinload(Order.items)
                .joinedload(OrderItem.product)
                .joinedload(Product.category),
                selectinload(Order.payments),
                selectinload(Order.shipments),
            )
            if order_id and order_id.strip():
                order = query.filter(Order.order_id == order_id.strip()).first()
            else:
                order = query.filter(
                    Order.order_number.ilike(order_number.strip())
                ).first()

            return (
                _serialize_order(order, include_relations=True)
                if order is not None
                else None
            )

        return self._run_read("get_order", None, _query)

    def list_all_orders(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return the most recent orders across all customers for admin inspection.

        Reason:
            Supports debugging, seed verification, and administrative dashboards
            without filtering by a specific user ID.

        Args:
            limit: Maximum number of order records to return. Defaults to ``100``.

        Returns:
            List of nested order dictionaries ordered descending by
            ``ordered_at``.
        """
        if limit <= 0:
            return []

        def _query(session: Session) -> List[Dict[str, Any]]:
            orders = (
                session.query(Order)
                .options(
                    joinedload(Order.customer),
                    selectinload(Order.items)
                    .joinedload(OrderItem.product)
                    .joinedload(Product.category),
                    selectinload(Order.payments),
                    selectinload(Order.shipments),
                )
                .order_by(Order.ordered_at.desc())
                .limit(limit)
                .all()
            )
            return [_serialize_order(order, include_relations=True) for order in orders]

        return self._run_read("list_all_orders", [], _query)

    def load_support_tickets(
        self,
        user_id: str,
        status_filter: Optional[List[str]] = None,
        include_messages: bool = True,
    ) -> List[Dict[str, Any]]:
        """Load support tickets for an external user with optional message threads.

        Reason:
            Bridges ``external_user_id`` to ``SupportTicket`` via ``Customer``
            and outer-joins ``Order`` (since ``SupportTicket.order_id`` is
            nullable for general non-order inquiries).

        Args:
            user_id: External user ID mapped to ``Customer.external_user_id``.
            status_filter: Optional list of ticket statuses (e.g., ``["OPEN",
                "IN_PROGRESS"]``).
            include_messages: When ``True``, includes chronological ticket thread
                messages.

        Returns:
            List of serialized support ticket dictionaries sorted descending by
            ``created_at``.
        """
        if not user_id or not user_id.strip():
            return []

        normalized_statuses = (
            [status.strip().upper() for status in status_filter if status.strip()]
            if status_filter
            else None
        )

        def _query(session: Session) -> List[Dict[str, Any]]:
            options = [
                joinedload(SupportTicket.customer),
                joinedload(SupportTicket.order),
            ]
            if include_messages:
                options.append(selectinload(SupportTicket.messages))

            query = (
                session.query(SupportTicket)
                .join(Customer, SupportTicket.customer_id == Customer.customer_id)
                .outerjoin(Order, SupportTicket.order_id == Order.order_id)
                .options(*options)
                .filter(Customer.external_user_id == user_id.strip())
            )
            if normalized_statuses:
                query = query.filter(SupportTicket.status.in_(normalized_statuses))

            tickets = query.order_by(SupportTicket.created_at.desc()).all()
            return [
                _serialize_support_ticket(ticket, include_messages=include_messages)
                for ticket in tickets
            ]

        return self._run_read("load_support_tickets", [], _query)

    def load_return_requests(
        self,
        user_id: str,
        status_filter: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Load return/refund requests for an external user.

        Reason:
            Joins ``ReturnRequest`` with ``Customer`` and ``Order`` while
            outer-joining ``OrderItem`` (because ``order_item_id`` is nullable
            when a return covers an entire order).

        Args:
            user_id: External user ID mapped to ``Customer.external_user_id``.
            status_filter: Optional list of return statuses to include.

        Returns:
            List of serialized return request dictionaries sorted descending by
            ``requested_at``.
        """
        if not user_id or not user_id.strip():
            return []

        normalized_statuses = (
            [status.strip().upper() for status in status_filter if status.strip()]
            if status_filter
            else None
        )

        def _query(session: Session) -> List[Dict[str, Any]]:
            query = (
                session.query(ReturnRequest)
                .join(Customer, ReturnRequest.customer_id == Customer.customer_id)
                .join(Order, ReturnRequest.order_id == Order.order_id)
                .outerjoin(
                    OrderItem,
                    ReturnRequest.order_item_id == OrderItem.order_item_id,
                )
                .options(
                    joinedload(ReturnRequest.customer),
                    joinedload(ReturnRequest.order),
                    joinedload(ReturnRequest.order_item)
                    .joinedload(OrderItem.product)
                    .joinedload(Product.category),
                )
                .filter(Customer.external_user_id == user_id.strip())
            )
            if normalized_statuses:
                query = query.filter(ReturnRequest.status.in_(normalized_statuses))

            returns = query.order_by(ReturnRequest.requested_at.desc()).all()
            return [_serialize_return_request(ret) for ret in returns]

        return self._run_read("load_return_requests", [], _query)

    def search_products(
        self,
        query_text: Optional[str] = None,
        category_name: Optional[str] = None,
        include_inactive: bool = False,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Search the product catalog with optional text and category filters.

        Reason:
            Uses ``outerjoin(Category)`` because ``Product.category_id`` is
            nullable, ensuring uncategorized products are still discoverable
            when no category filter is applied.

        Args:
            query_text: Optional substring matched case-insensitively against
                product name, description, or SKU.
            category_name: Optional substring matched case-insensitively against
                ``Category.name``.
            include_inactive: When ``False``, excludes ``INACTIVE`` and
                ``ARCHIVED`` products. Defaults to ``False``.
            limit: Maximum number of products to return. Defaults to ``50``.

        Returns:
            List of serialized product dictionaries with nested category info.
        """
        if limit <= 0:
            return []

        def _query(session: Session) -> List[Dict[str, Any]]:
            query = (
                session.query(Product)
                .outerjoin(Category, Product.category_id == Category.category_id)
                .options(joinedload(Product.category))
            )

            if include_inactive:
                query = query.filter(Product.status != "ARCHIVED")
            else:
                query = query.filter(Product.status.notin_(["INACTIVE", "ARCHIVED"]))

            if query_text and query_text.strip():
                pattern = f"%{query_text.strip()}%"
                query = query.filter(
                    Product.name.ilike(pattern)
                    | Product.description.ilike(pattern)
                    | Product.sku.ilike(pattern)
                )

            if category_name and category_name.strip():
                query = query.filter(
                    Category.name.ilike(f"%{category_name.strip()}%")
                )

            products = query.order_by(Product.name.asc()).limit(limit).all()
            return [_serialize_product(product) for product in products]

        return self._run_read("search_products", [], _query)


def get_crm_client() -> CRMDatabaseClient:
    """Return the module-level singleton ``CRMDatabaseClient`` instance.

    Reason:
        Reuses a single client (and underlying SQLAlchemy engine/pool) across
        callers instead of reconstructing client wrappers per request.

    Returns:
        Shared ``CRMDatabaseClient`` singleton instance.
    """
    global _crm_client
    if _crm_client is None:
        _crm_client = CRMDatabaseClient()
    return _crm_client
