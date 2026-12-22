"""
Customer-friendly labels for e-commerce support workflow events.

These labels describe progress for the UI; they do not expose internal
reasoning. Tool labels use the CRM actions and routes supported by the agent.
"""

from typing import Optional, Tuple


STAGE_LABELS: dict[str, str] = {
    "cache": "Checking for a saved answer",
    "cag": "Checking for a saved answer",
    "recall_st": "Loading recent conversation history",
    "recall_lt": "Checking saved customer preferences",
    "customer": "Checking customer context",
    "route": "Choosing how to help",
    "guardrail": "Checking that the request is supported",
    "tool": "Looking up the requested information",
    "synth": "Preparing your response",
    "save": "Saving this conversation",
}


# Labels are keyed by (route, action); ``None`` identifies a route-level label.
_TOOL_LABELS: dict[Tuple[str, Optional[str]], str] = {
    ("crm", "lookup_customer"): "Looking up your customer profile",
    ("crm", "search_products"): "Searching the product catalog",
    ("crm", "get_order_status"): "Checking your order status",
    ("crm", "create_support_ticket"): "Creating a customer support ticket",
    ("crm", "create_return_request"): "Submitting your return request",
    ("rag", "search"): "Searching store policies and product guidance",
    ("rag", None): "Searching the store knowledge base",
    ("web_search", "search"): "Searching current public web information",
    ("web_search", None): "Searching current public web information",
    ("direct", None): "Preparing a direct response",
    ("multi", None): "Handling your request with multiple tools",
    ("cag_hit", None): "Using a saved answer",
    ("cache_hit", None): "Using a saved answer",
    ("out_of_scope", None): "Explaining what support can help with",
}


def tool_label(route: str, action: Optional[str] = None) -> str:
    """
    Return a customer-friendly label for a route or tool action.

    Args:
        route: Selected agent route, such as ``"crm"`` or ``"rag"``.
        action: Optional action name handled by that route.

    Returns:
        The configured progress label, or a readable fallback.
    """
    return (
        _TOOL_LABELS.get((route, action))
        or _TOOL_LABELS.get((route, None))
        or f"Running {route}{' / ' + action if action else ''}"
    )


def stage_label(stage: str) -> str:
    """
    Return a customer-friendly label for an agent workflow stage.

    Args:
        stage: Internal stage identifier, such as ``"guardrail"``.

    Returns:
        The configured progress label, or a readable fallback.
    """
    return STAGE_LABELS.get(stage, stage.replace("_", " ").capitalize())
