"""Unit tests for the CRM service package (`src.services.crm_service`)."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from src.infrastructure.db.crm_models import (
    Base,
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
from src.services.crm_service import (
    CRMDatabaseClient,
    EcommerceDataGenerator,
    get_crm_client,
    get_data_generator,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(type_, compiler, **kw):
    """Allow PostgreSQL JSONB columns to compile cleanly in in-memory SQLite tests."""
    return "JSON"


def _build_seeded_client() -> CRMDatabaseClient:
    """Create an in-memory SQLite engine seeded with realistic CRM test rows."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    now = datetime.now(timezone.utc)

    with SessionLocal() as session:
        cat_electronics = Category(
            category_id="cat_elec",
            name="Electronics",
            description="Consumer electronics",
            active=True,
        )
        session.add(cat_electronics)

        prod_laptop = Product(
            product_id="prod_1",
            category_id="cat_elec",
            sku="SKU-LAP-001",
            name="Pro Laptop 14",
            description="Lightweight laptop",
            price=Decimal("999.00"),
            currency="USD",
            stock_quantity=10,
            status="ACTIVE",
            attributes={"ram": "16GB"},
        )
        prod_uncat = Product(
            product_id="prod_2",
            category_id=None,  # Nullable category_id must still work via outerjoin
            sku="SKU-MISC-002",
            name="Travel Adapter",
            description="Universal adapter",
            price=Decimal("19.50"),
            currency="USD",
            stock_quantity=25,
            status="ACTIVE",
            attributes={},
        )
        prod_archived = Product(
            product_id="prod_3",
            category_id="cat_elec",
            sku="SKU-OLD-003",
            name="Legacy Cable",
            description="Discontinued",
            price=Decimal("5.00"),
            currency="USD",
            stock_quantity=0,
            status="ARCHIVED",
            attributes={},
        )
        session.add_all([prod_laptop, prod_uncat, prod_archived])

        cust_1 = Customer(
            customer_id="cust_1",
            external_user_id="ext_user_1",
            full_name="Aarav Perera",
            email="aarav@example.com",
            phone="+1-555-0101",
            status="ACTIVE",
            metadata_json={"tier": "GOLD"},
        )
        cust_2 = Customer(
            customer_id="cust_2",
            external_user_id="ext_user_2",
            full_name="Maya Fernando",
            email="maya@example.com",
            phone="+1-555-0102",
            status="ACTIVE",
            metadata_json={},
        )
        session.add_all([cust_1, cust_2])

        order_recent = Order(
            order_id="ord_recent",
            customer_id="cust_1",
            order_number="ORD-1001",
            status="SHIPPED",
            subtotal=Decimal("999.00"),
            shipping_fee=Decimal("0.00"),
            discount=Decimal("0.00"),
            total_amount=Decimal("999.00"),
            currency="USD",
            ordered_at=now - timedelta(days=2),
        )
        order_old = Order(
            order_id="ord_old",
            customer_id="cust_1",
            order_number="ORD-0900",
            status="DELIVERED",
            subtotal=Decimal("19.50"),
            shipping_fee=Decimal("5.00"),
            discount=Decimal("0.00"),
            total_amount=Decimal("24.50"),
            currency="USD",
            ordered_at=now - timedelta(days=45),
        )
        order_other_user = Order(
            order_id="ord_other",
            customer_id="cust_2",
            order_number="ORD-2001",
            status="PENDING",
            subtotal=Decimal("19.50"),
            shipping_fee=Decimal("0.00"),
            discount=Decimal("0.00"),
            total_amount=Decimal("19.50"),
            currency="USD",
            ordered_at=now - timedelta(days=1),
        )
        session.add_all([order_recent, order_old, order_other_user])

        item_recent = OrderItem(
            order_item_id="oi_1",
            order_id="ord_recent",
            product_id="prod_1",
            product_name="Pro Laptop 14",
            sku="SKU-LAP-001",
            quantity=1,
            unit_price=Decimal("999.00"),
            line_total=Decimal("999.00"),
            product_snapshot={"sku": "SKU-LAP-001"},
        )
        session.add(item_recent)

        payment_recent = Payment(
            payment_id="pay_1",
            order_id="ord_recent",
            provider="stripe",
            method="CARD",
            status="CAPTURED",
            amount=Decimal("999.00"),
            currency="USD",
            paid_at=now - timedelta(days=2),
        )
        shipment_recent = Shipment(
            shipment_id="ship_1",
            order_id="ord_recent",
            carrier="DHL",
            tracking_number="TRK-999",
            status="IN_TRANSIT",
            shipped_at=now - timedelta(days=1),
        )
        session.add_all([payment_recent, shipment_recent])

        ticket = SupportTicket(
            ticket_id="tkt_1",
            customer_id="cust_1",
            order_id=None,  # Nullable order_id must still load via outerjoin
            subject="Account email update",
            description="Need to update my email address.",
            category="ACCOUNT",
            priority="NORMAL",
            status="OPEN",
            source="AI_AGENT",
        )
        msg_1 = TicketMessage(
            message_id="msg_1",
            ticket_id="tkt_1",
            sender_type="CUSTOMER",
            sender_id="cust_1",
            content="Please update my email.",
            created_at=now - timedelta(minutes=10),
        )
        msg_2 = TicketMessage(
            message_id="msg_2",
            ticket_id="tkt_1",
            sender_type="AI_AGENT",
            sender_id="agent",
            content="Sure, I can help with that.",
            created_at=now - timedelta(minutes=5),
        )
        session.add_all([ticket, msg_1, msg_2])

        ret_req = ReturnRequest(
            return_id="ret_1",
            customer_id="cust_1",
            order_id="ord_old",
            order_item_id=None,
            reason="No longer needed",
            quantity=1,
            status="REQUESTED",
            refund_amount=Decimal("24.50"),
            requested_at=now - timedelta(days=10),
        )
        session.add(ret_req)
        session.commit()

    return CRMDatabaseClient(engine=engine)


def test_package_public_exports():
    assert CRMDatabaseClient is not None
    assert EcommerceDataGenerator is not None
    assert callable(get_crm_client)
    assert callable(get_data_generator)


def test_crm_client_identity_mapping_and_order_window():
    client = _build_seeded_client()

    customer = client.get_customer_by_user_id("ext_user_1")
    assert customer is not None
    assert customer["customer_id"] == "cust_1"
    assert customer["metadata"] == {"tier": "GOLD"}
    assert client.get_customer("cust_1")["email"] == "aarav@example.com"
    assert client.get_customer_by_user_id("missing-user") is None

    # Default days_back=30 excludes the 45-day-old order and returns detached-safe dicts
    recent_orders = client.load_orders("ext_user_1", days_back=30)
    assert len(recent_orders) == 1
    order = recent_orders[0]
    assert order["order_number"] == "ORD-1001"
    assert order["total_amount"] == 999.0
    assert order["customer"]["full_name"] == "Aarav Perera"
    assert order["items"][0]["category_name"] == "Electronics"
    assert order["payments"][0]["status"] == "CAPTURED"
    assert order["shipments"][0]["tracking_number"] == "TRK-999"

    # Wider window + status filter
    delivered = client.load_orders(
        "ext_user_1",
        days_back=60,
        status_filter=["delivered"],
    )
    assert [o["order_number"] for o in delivered] == ["ORD-0900"]


def test_crm_client_point_admin_tickets_returns_and_products():
    client = _build_seeded_client()

    by_number = client.get_order(order_number="ord-1001")
    assert by_number is not None
    assert by_number["order_id"] == "ord_recent"

    all_orders = client.list_all_orders(limit=2)
    assert len(all_orders) == 2

    tickets = client.load_support_tickets("ext_user_1")
    assert len(tickets) == 1
    assert tickets[0]["order"] is None
    assert [m["message_id"] for m in tickets[0]["messages"]] == ["msg_1", "msg_2"]

    returns = client.load_return_requests("ext_user_1")
    assert len(returns) == 1
    assert returns[0]["order_item"] is None
    assert returns[0]["refund_amount"] == 24.5

    # Uncategorized product appears via outerjoin, archived product is excluded
    products = client.search_products()
    assert {p["sku"] for p in products} == {"SKU-LAP-001", "SKU-MISC-002"}
    assert len(client.search_products(category_name="Electronics")) == 1


def test_crm_client_closes_session_and_returns_safe_default_on_error():
    client = _build_seeded_client()
    mock_session = MagicMock()
    mock_session.query.side_effect = RuntimeError("db unavailable")
    mock_session.get.side_effect = RuntimeError("db unavailable")
    client._session_factory = MagicMock(return_value=mock_session)

    assert client.load_orders("ext_user_1") == []
    assert client.get_customer("cust_1") is None
    assert mock_session.close.call_count == 2


def test_data_generator_defensive_json_round_robin_and_caching():
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = SimpleNamespace(
        content=(
            "Here is the JSON you requested:\n```json\n"
            '[{"name": "Wireless Mouse", "description": "Ergonomic mouse", '
            '"price": 25.5, "sku": "WM-1", "stock_quantity": 10, "attributes": {}},'
            '{"name": "Cotton Tee", "description": "Soft tee", '
            '"price": 18.0, "sku": "CT-2", "stock_quantity": 20, "attributes": {}},'
            '{"name": "Ceramic Mug", "description": "350ml mug", '
            '"price": 12.0, "sku": "CM-3", "stock_quantity": 30, "attributes": {}}]'
            "\n```\nLet me know if you need more!"
        )
    )

    gen = EcommerceDataGenerator(llm=mock_llm)
    products_first = gen.generate_products(n=3, categories=["Tech", "Apparel"])
    products_second = gen.generate_products(n=3, categories=["Tech", "Apparel"])

    assert len(products_first) == 3
    assert [p["category"] for p in products_first] == ["Tech", "Apparel", "Tech"]
    assert products_first == products_second
    # Second identical request must be served from cache
    assert mock_llm.invoke.call_count == 1

    gen.clear_cache()
    gen.generate_products(n=3, categories=["Tech", "Apparel"])
    assert mock_llm.invoke.call_count == 2


def test_data_generator_graceful_fallback_and_unique_identifiers():
    failing_llm = MagicMock()
    failing_llm.invoke.side_effect = TimeoutError("API timeout")

    gen = EcommerceDataGenerator(llm=failing_llm)

    customers = gen.generate_customers(n=9)
    assert len(customers) == 9
    assert len({c["email"] for c in customers}) == 9

    products = gen.generate_products(n=7, categories=["CatA", "CatB"])
    assert len(products) == 7
    assert len({p["sku"] for p in products}) == 7
    assert products[0]["category"] == "CatA"
    assert products[1]["category"] == "CatB"

    tickets = gen.generate_support_tickets(n=6, category="delivery")
    assert len(tickets) == 6
    assert all(t["category"] == "DELIVERY" for t in tickets)

    reasons = gen.generate_return_reasons(n=6, category="Electronics")
    assert len(reasons) == 6
    assert all(r["reason"].startswith("[Electronics]") for r in reasons)

    notes = gen.generate_order_notes(n=6)
    assert len(notes) == 6
    assert gen.generate_customers(n=0) == []
