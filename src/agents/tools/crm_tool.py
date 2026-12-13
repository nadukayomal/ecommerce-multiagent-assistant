"""
CRM Tool — Customer lookup, product search, order tracking, tickets, and returns.

Exposes 5 actions for the routing engine:
1. lookup_customer        — find customer by email/phone/ID + recent orders
2. search_products        — search products by name/SKU/category
3. get_order_status       — check order items, payment, and shipment tracking
4. create_support_ticket  — create a customer support case
5. create_return_request  — submit a return/refund request for an order

All actions return plain-text summaries for the synthesiser LLM.
"""

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from loguru import logger
from sqlalchemy.orm import sessionmaker

from src.infrastructure.db.crm_models import (
    Category,
    Customer,
    Order,
    OrderItem,
    Product,
    ReturnRequest,
    SupportTicket,
    TicketMessage,
)
from src.infrastructure.db.sql_client import get_sql_engine
from src.infrastructure.observability import observe, update_current_observation



class CRMTool:
    """
    E-commerce CRM tool for the routing-engine agent.   

    Each public method corresponds to one routable action and returns
    a concise human-readable string for the synthesiser LLM.
    """

    def __init__(self) -> None:
        self.engine = get_sql_engine()
        self._session_factory = sessionmaker(bind=self.engine)

    def _session(self):
        return self._session_factory()

    @staticmethod
    def _fmt_dt(dt: Optional[datetime]) -> str:
        if not dt:
            return "N/A"
        return dt.strftime("%Y-%m-%d %H:%M UTC")

    # ── 1. lookup_customer ────────────────────────────────────
    def lookup_customer(
                        self,
                        email: Optional[str] = None,
                        phone: Optional[str] = None,
                        customer_id: Optional[str] = None,
                        external_user_id: Optional[str] = None,
                        name: Optional[str] = None,
                        ) -> str:
        """Find a customer profile and their 5 most recent orders."""  

        session = self._session()
        try:
            query = session.query(Customer)
            if customer_id:
                query = query.filter(Customer.customer_id == customer_id)
            elif external_user_id:
                query = query.filter(Customer.external_user_id == external_user_id)
            elif email:
                query = query.filter(Customer.email.ilike(email.strip()))
            elif phone:
                query = query.filter(Customer.phone == phone.strip())
            elif name:
                query = query.filter(Customer.full_name.ilike(f"%{name.strip()}%"))
            else:
                return "No search criteria provided. Supply email, phone, name, or customer ID."

            customers = query.limit(5).all()
            if not customers:
                return "No customer found matching the given criteria."

            lines: List[str] = []
            for cust in customers:
                lines.append(
                    f"• {cust.full_name} | Email: {cust.email or 'N/A'} "
                    f"| Phone: {cust.phone or 'N/A'} | Status: {cust.status} "
                    f"| ID: {cust.customer_id}"
                )
                recent_orders = (
                    session.query(Order)
                    .filter(Order.customer_id == cust.customer_id)
                    .order_by(Order.ordered_at.desc())
                    .limit(5)
                    .all()
                )
                if recent_orders:
                    lines.append("  Recent orders:")
                    for ord_ in recent_orders:
                        lines.append(
                            f"    - {ord_.order_number} ({self._fmt_dt(ord_.ordered_at)}) "
                            f"| Total: {ord_.currency} {ord_.total_amount:.2f} "
                            f"| Status: {ord_.status}"
                        )
                else:
                    lines.append("  No orders found.")
            return "\n".join(lines)

        except Exception as exc:
            logger.error("lookup_customer failed: {}", exc)
            return f"Error looking up customer: {exc}"
        finally:
            session.close()

    # ── 2. search_products ────────────────────────────────────
    def search_products(
                        self,
                        query_text: Optional[str] = None,
                        sku: Optional[str] = None,
                        category: Optional[str] = None,
                        ) -> str:
        """Search products by name/description, SKU, or category."""
        session = self._session()
        try:
            query = session.query(Product).filter(Product.status != "ARCHIVED")

            if sku:
                query = query.filter(Product.sku.ilike(sku.strip()))
            if query_text:
                pattern = f"%{query_text.strip()}%"
                query = query.filter(
                    Product.name.ilike(pattern) | Product.description.ilike(pattern)
                )
            if category:
                query = query.join(Category).filter(
                    Category.name.ilike(f"%{category.strip()}%")
                )

            products = query.limit(10).all()
            if not products:
                return "No products found matching the given criteria."

            lines: List[str] = []
            for prod in products:
                cat_name = prod.category.name if prod.category else "Uncategorized"
                lines.append(
                    f"• {prod.name} (SKU: {prod.sku}) | Category: {cat_name} "
                    f"| Price: {prod.currency} {prod.price:.2f} "
                    f"| Stock: {prod.stock_quantity} ({prod.status}) "
                    f"| ID: {prod.product_id}"
                )
            return "\n".join(lines)

        except Exception as exc:
            logger.error("search_products failed: {}", exc)
            return f"Error searching products: {exc}"
        finally:
            session.close()

    # ── 3. get_order_status ───────────────────────────────────
    def get_order_status(
                        self,
                        order_number: Optional[str] = None,
                        order_id: Optional[str] = None,
                        ) -> str:
        """Retrieve order items, payment status, and shipment tracking."""
        session = self._session()
        try:
            if order_number:
                order = (
                    session.query(Order)
                    .filter(Order.order_number.ilike(order_number.strip()))
                    .first()
                )
            elif order_id:
                order = session.get(Order, order_id.strip())
            else:
                return "Please provide an order number or order ID."

            if not order:
                return "Order not found."

            lines = [
                f"Order {order.order_number} (ID: {order.order_id})",
                f"  Status: {order.status} | Ordered: {self._fmt_dt(order.ordered_at)}",
                f"  Total: {order.currency} {order.total_amount:.2f} "
                f"(Subtotal: {order.subtotal:.2f}, Shipping: {order.shipping_fee:.2f}, Discount: {order.discount:.2f})",
            ]

            if order.items:
                lines.append("  Items:")
                for item in order.items:
                    lines.append(
                        f"    - {item.product_name} x{item.quantity} "
                        f"@ {order.currency} {item.unit_price:.2f} (Line: {item.line_total:.2f})"
                    )

            if order.payments:
                latest_pay = order.payments[-1]
                lines.append(
                    f"  Payment: {latest_pay.status} via {latest_pay.method} "
                    f"({latest_pay.currency} {latest_pay.amount:.2f})"
                )

            if order.shipments:
                for ship in order.shipments:
                    lines.append(
                        f"  Shipment: {ship.status} | Carrier: {ship.carrier or 'N/A'} "
                        f"| Tracking: {ship.tracking_number or 'N/A'} "
                        f"| ETA: {self._fmt_dt(ship.estimated_delivery_at)}"
                    )
            else:
                lines.append("  Shipment: Not yet dispatched.")

            return "\n".join(lines)

        except Exception as exc:
            logger.error("get_order_status failed: {}", exc)
            return f"Error fetching order status: {exc}"
        finally:
            session.close()

    # ── 4. create_support_ticket ──────────────────────────────
    def create_support_ticket(
                                self,
                                customer_id: str,
                                subject: str,
                                description: str,
                                order_id: Optional[str] = None,
                                category: Optional[str] = None,
                                priority: str = "NORMAL",
                                ) -> str:
        """Create a support ticket and log the initial customer/AI message."""
        session = self._session()
        try:
            customer = session.get(Customer, customer_id)
            if not customer:
                return f"Customer {customer_id} not found."

            if order_id and not session.get(Order, order_id):
                return f"Order {order_id} not found."

            valid_priorities = {"LOW", "NORMAL", "HIGH", "URGENT"}
            norm_priority = priority.upper() if priority.upper() in valid_priorities else "NORMAL"

            ticket_id = f"tkt_{uuid.uuid4().hex[:10]}"
            ticket = SupportTicket(
                ticket_id=ticket_id,
                customer_id=customer_id,
                order_id=order_id,
                subject=subject,
                description=description,
                category=category,
                priority=norm_priority,
                status="OPEN",
                source="AI_AGENT",
            )
            session.add(ticket)

            initial_msg = TicketMessage(
                message_id=f"msg_{uuid.uuid4().hex[:10]}",
                ticket_id=ticket_id,
                sender_type="CUSTOMER",
                sender_id=customer_id,
                content=description,
            )
            session.add(initial_msg)
            session.commit()

            return (
                f"  Support ticket created!\n"
                f"  Ticket ID: {ticket_id}\n"
                f"  Customer: {customer.full_name}\n"
                f"  Subject: {subject}\n"
                f"  Priority: {norm_priority} | Status: OPEN"
            )

        except Exception as exc:
            session.rollback()
            logger.error("create_support_ticket failed: {}", exc)
            return f"Error creating support ticket: {exc}"
        finally:
            session.close()
    
    # ── 5. create_return_request ──────────────────────────────
    def create_return_request(
                                self,
                                customer_id: str,
                                order_id: str,
                                reason: str,
                                order_item_id: Optional[str] = None,
                                quantity: int = 1,
                                description: Optional[str] = None,
                                ) -> str:
        """Submit a product return/refund request for an order."""
        session = self._session()
        try:
            order = session.get(Order, order_id)
            if not order:
                return f"Order {order_id} not found."
            if order.customer_id != customer_id:
                return f"Order {order_id} does not belong to customer {customer_id}."
            if order.status not in ("DELIVERED", "SHIPPED", "CONFIRMED", "PROCESSING"):
                return f"Order {order.order_number} cannot be returned in status {order.status}."

            refund_amount = order.total_amount
            if order_item_id:
                item = session.get(OrderItem, order_item_id)
                if not item or item.order_id != order_id:
                    return f"Order item {order_item_id} not found on order {order.order_number}."
                if quantity > item.quantity:
                    return f"Requested quantity ({quantity}) exceeds purchased quantity ({item.quantity})."
                refund_amount = item.unit_price * quantity

            return_id = f"ret_{uuid.uuid4().hex[:10]}"
            ret = ReturnRequest(
                return_id=return_id,
                customer_id=customer_id,
                order_id=order_id,
                order_item_id=order_item_id,
                reason=reason,
                description=description,
                quantity=quantity,
                status="REQUESTED",
                refund_amount=refund_amount,
                requested_at=datetime.now(timezone.utc),
            )
            session.add(ret)
            session.commit()

            return (
                f"  Return request submitted!\n"
                f"  Return ID: {return_id}\n"
                f"  Order: {order.order_number}\n"
                f"  Reason: {reason}\n"
                f"  Estimated Refund: {order.currency} {refund_amount:.2f}\n"
                f"  Status: REQUESTED"
            )

        except Exception as exc:
            session.rollback()
            logger.error("create_return_request failed: {}", exc)
            return f"Error creating return request: {exc}"
        finally:
            session.close()

    # ── dispatch ──────────────────────────────────────────────
    @observe(name="crm_dispatch")
    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """Dispatch an e-commerce CRM action by name with latency tracing."""
        handler_map = {
            "lookup_customer": self.lookup_customer,
            "search_products": self.search_products,
            "get_order_status": self.get_order_status,
            "create_support_ticket": self.create_support_ticket,
            "create_return_request": self.create_return_request,
        }
        handler = handler_map.get(action)
        
        if not handler:
            return f"Unknown CRM action: {action}. Available: {list(handler_map.keys())}"

        update_current_observation(input=f"action={action} params={params}")

        start = time.perf_counter()
        result = handler(**params)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        update_current_observation(
            output=result[:500],
            metadata={"action": action, "latency_ms": latency_ms},
        )
        return result