"""Expose the e-commerce CRM actions through a FastMCP server."""

from loguru import logger
from mcp.server.fastmcp import FastMCP

from src.agents.tools.crm_tool import CRMTool


mcp = FastMCP("ecommerce-customer-crm")
_crm: CRMTool | None = None


def _get_crm() -> CRMTool:
    """Create and return the shared CRM tool instance.

    Returns:
        The initialized CRM tool.
    """
    global _crm
    if _crm is None:
        logger.info("Initializing CRMTool inside MCP server.")
        _crm = CRMTool()
    return _crm


@mcp.tool()
def lookup_customer(
    email: str | None = None,
    phone: str | None = None,
    customer_id: str | None = None,
    external_user_id: str | None = None,
    name: str | None = None,
    ) -> str:
    """
    Find a customer profile and recent orders by customer details.

    Args:
        email: Customer email address.
        phone: Customer phone number.
        customer_id: Internal customer ID.
        external_user_id: Customer ID from an external identity provider.
        name: Customer name.

    Returns:
        A text summary of matching customer details and recent orders.
    """
    return _get_crm().dispatch(
        "lookup_customer",
        {
            "email": email,
            "phone": phone,
            "customer_id": customer_id,
            "external_user_id": external_user_id,
            "name": name,
        },
    )


@mcp.tool()
def search_products(
    query_text: str | None = None,
    sku: str | None = None,
    category: str | None = None,
    ) -> str:
    """
    Search the product catalog by text, SKU, or category.

    Args:
        query_text: Text to match against product names and descriptions.
        sku: Product SKU to search for.
        category: Product category to search for.

    Returns:
        A text summary of matching products, prices, and stock.
    """
    return _get_crm().dispatch(
        "search_products",
        {"query_text": query_text, "sku": sku, "category": category},
    )


@mcp.tool()
def get_order_status(
    order_number: str | None = None,
    order_id: str | None = None,
    ) -> str:
    """
    Retrieve order, payment, and shipment information.

    Args:
        order_number: Customer-facing order number.
        order_id: Internal order ID.

    Returns:
        A text summary of the order and its current status.
    """
    return _get_crm().dispatch(
        "get_order_status",
        {"order_number": order_number, "order_id": order_id},
    )


@mcp.tool()
def create_support_ticket(
    customer_id: str,
    subject: str,
    description: str,
    order_id: str | None = None,
    category: str | None = None,
    priority: str = "NORMAL",
    ) -> str:
    """
    Create a customer support ticket.

    Args:
        customer_id: Internal ID of the customer opening the ticket.
        subject: Short ticket title.
        description: Details of the customer's support issue.
        order_id: Optional related order ID.
        category: Optional support category.
        priority: Ticket priority: LOW, NORMAL, HIGH, or URGENT.

    Returns:
        A text confirmation or error message from the CRM.
    """
    return _get_crm().dispatch(
        "create_support_ticket",
        {
            "customer_id": customer_id,
            "subject": subject,
            "description": description,
            "order_id": order_id,
            "category": category,
            "priority": priority,
        },
    )


@mcp.tool()
def create_return_request(
    customer_id: str,
    order_id: str,
    reason: str,
    order_item_id: str | None = None,
    quantity: int = 1,
    description: str | None = None,
    ) -> str:
    """
    Submit a return or refund request for an order.

    Args:
        customer_id: Internal ID of the customer requesting the return.
        order_id: Internal ID of the order to return.
        reason: Reason for the return.
        order_item_id: Optional ID of the specific order item.
        quantity: Number of units to return.
        description: Optional additional details about the request.

    Returns:
        A text confirmation or error message from the CRM.
    """
    return _get_crm().dispatch(
        "create_return_request",
        {
            "customer_id": customer_id,
            "order_id": order_id,
            "reason": reason,
            "order_item_id": order_item_id,
            "quantity": quantity,
            "description": description,
        },
    )


if __name__ == "__main__":
    logger.info("Starting customer-agent-crm MCP server on stdio...")
    mcp.run()
