"""
Route e-commerce customer requests to CRM, knowledge-base, web, or direct paths.

The router builds an LLM prompt, parses its JSON response, validates routes and
CRM actions, and records the model's usage in the current observation.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from loguru import logger

from src.infrastructure.observability import observe, update_current_observation
from src.prompts.agent_prompt import build_router_prompt


VALID_ROUTES = {"crm", "rag", "web_search", "direct"}
VALID_CRM_ACTIONS = {
    "lookup_customer",
    "search_products",
    "get_order_status",
    "create_support_ticket",
    "create_return_request",
}
DEFAULT_CRM_ACTION = "lookup_customer"
MAX_ROUTES = 3


@dataclass
class RouteDecision:
    """Represent the selected route, action, confidence, and parameters."""

    route: str = "direct"
    confidence: float = 0.0
    reasoning: str = ""
    action: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiRouteDecision:
    """Collect route decisions for a request that may need multiple tools."""

    decisions: List[RouteDecision] = field(default_factory=list)

    @property
    def is_multi_route(self) -> bool:
        """
        Return whether the request has more than one route decision.

        Returns:
            True when multiple decisions are present; otherwise, False.
        """
        return len(self.decisions) > 1

    @property
    def primary(self) -> RouteDecision:
        """
        Return the first decision, or a default direct decision.

        Returns:
            The first route decision when available; otherwise, a direct route.
        """
        return self.decisions[0] if self.decisions else RouteDecision()


class QueryRouter:
    """Use an LLM to choose supported e-commerce tools for customer queries."""

    def __init__(self, llm: Any) -> None:
        """
        Initialize the router with a synchronous and asynchronous LLM.

        Args:
            llm: Chat model that provides ``invoke`` and ``ainvoke`` methods.

        Returns:
            None.
        """
        self.llm = llm

    @observe(name="router", as_type="generation")
    def route(self, user_query: str, memory_context: str = "") -> MultiRouteDecision:
        """
        Route a query using the model's synchronous interface.

        Args:
            user_query: Customer's message to classify.
            memory_context: Relevant conversation or customer memory, if any.

        Returns:
            The validated route decision or a direct fallback decision.
        """
        return self._call(user_query, memory_context)

    @observe(name="router", as_type="generation")
    async def aroute(self, user_query: str, memory_context: str = "") -> MultiRouteDecision:
        """
        Route a query using the model's asynchronous interface.

        Args:
            user_query: Customer's message to classify.
            memory_context: Relevant conversation or customer memory, if any.

        Returns:
            The validated route decision or a direct fallback decision.
        """
        return await self._acall(user_query, memory_context)

    def _build_messages(self, user_query: str, memory_context: str) -> List[Dict[str, str]]:
        """
        Build the system and user messages sent to the router model.

        Args:
            user_query: Customer's message to classify.
            memory_context: Relevant conversation or customer memory, if any.

        Returns:
            A list containing the system prompt and formatted user prompt.
        """
        system_prompt, user_prompt = build_router_prompt(
            user_message=user_query,
            memory_context=memory_context,
        )
        update_current_observation(
            input=user_prompt[:1000],
            model=self._model_name(),
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _record_usage(self, content: str, response: Any) -> None:
        """
        Record the model response and available token usage.

        Args:
            content: Text returned by the model.
            response: Original model response, including optional metadata.

        Returns:
            None.
        """
        usage = {}
        if hasattr(response, "response_metadata"):
            meta = response.response_metadata or {}
            token_usage = meta.get("token_usage") or meta.get("usage", {})
            if token_usage:
                usage = {
                    "input": token_usage.get("prompt_tokens", 0),
                    "output": token_usage.get("completion_tokens", 0),
                    "total": token_usage.get("total_tokens", 0),
                }
        update_current_observation(
            output=content[:500],
            usage=usage if usage else None,
        )

    @staticmethod
    def _content(response: Any) -> str:
        """
        Extract text from a model response.

        Args:
            response: Model response with optional ``content`` attribute.

        Returns:
            The response content, or its string representation.
        """
        return response.content if hasattr(response, "content") else str(response)

    def _call(self, user_query: str, memory_context: str) -> MultiRouteDecision:
        """
        Call the model synchronously and parse its routing response.

        Args:
            user_query: Customer's message to classify.
            memory_context: Relevant conversation or customer memory, if any.

        Returns:
            Parsed route decisions, or a direct decision if the model call fails.
        """
        try:
            response = self.llm.invoke(self._build_messages(user_query, memory_context))
            content = self._content(response)
            self._record_usage(content, response)
        except Exception as exc:
            logger.error("Router LLM call failed: {}", exc)
            return MultiRouteDecision(decisions=[
                RouteDecision(route="direct", confidence=0.0, reasoning=f"Router LLM error: {exc}")
            ])

        return self._parse_response(content)

    async def _acall(self, user_query: str, memory_context: str) -> MultiRouteDecision:
        """
        Call the model asynchronously and parse its routing response.

        Args:
            user_query: Customer's message to classify.
            memory_context: Relevant conversation or customer memory, if any.

        Returns:
            Parsed route decisions, or a direct decision if the model call fails.
        """
        try:
            response = await self.llm.ainvoke(self._build_messages(user_query, memory_context))
            content = self._content(response)
            self._record_usage(content, response)
        except Exception as exc:
            logger.error("Router LLM async call failed: {}", exc)
            return MultiRouteDecision(decisions=[
                RouteDecision(route="direct", confidence=0.0, reasoning=f"Router LLM error: {exc}")
            ])

        return self._parse_response(content)

    def _model_name(self) -> str:
        """
        Get the configured model name for observation metadata.

        Returns:
            The model's ``model_name`` or ``model`` value, or ``"unknown"``.
        """
        if hasattr(self.llm, "model_name"):
            return self.llm.model_name
        if hasattr(self.llm, "model"):
            return self.llm.model
        return "unknown"

    def _parse_response(self, raw: str) -> MultiRouteDecision:
        """
        Parse and validate the model's JSON routing response.

        Args:
            raw: Raw response text returned by the router model.

        Returns:
            Up to ``MAX_ROUTES`` unique valid decisions. Invalid or empty
            responses become a direct decision.
        """
        text = raw.strip()

        # Models may wrap JSON in markdown fences or add text around it.
        if text.startswith("```"):
            text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
        text = text.strip()

        start = text.find("{")
        end = text.rfind("}")

        # Parse only the outermost JSON object to tolerate surrounding prose.
        if start == -1 or end == -1:
            logger.warning("Router output is not JSON; falling back to direct.")
            return MultiRouteDecision(decisions=[
                RouteDecision(route="direct", confidence=0.0,
                              reasoning="Failed to parse router output as JSON.")
            ])

        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            logger.warning("Router JSON parse error: {}", exc)
            return MultiRouteDecision(decisions=[
                RouteDecision(route="direct", confidence=0.0,
                              reasoning=f"JSON parse error: {exc}")
            ])

        # Cap fan-out so a malformed response cannot trigger too many tools.
        if "routes" in data and isinstance(data["routes"], list):
            route_dicts = data["routes"][:MAX_ROUTES]
        else:
            route_dicts = [data]

        decisions: List[RouteDecision] = []
        seen_routes: set[str] = set()

        for rd in route_dicts:
            route = rd.get("route", "direct")
            if route not in VALID_ROUTES:
                logger.warning("Invalid route '{}'; skipping.", route)
                continue

            # Keep only the first entry for each route.
            if route in seen_routes:
                continue

            seen_routes.add(route)

            action = rd.get("action")
            if route == "crm" and action not in VALID_CRM_ACTIONS:
                logger.warning(
                    "Invalid CRM action '{}'; defaulting to {}.",
                    action,
                    DEFAULT_CRM_ACTION,
                )
                action = DEFAULT_CRM_ACTION

            decisions.append(RouteDecision(
                route=route,
                confidence=float(rd.get("confidence", 0.5)),
                reasoning=rd.get("reasoning", ""),
                action=action if route == "crm" else None,
                params=rd.get("params", {}),
            ))

        if not decisions:
            decisions = [RouteDecision(route="direct", confidence=0.0,
                                       reasoning="No valid routes parsed.")]

        return MultiRouteDecision(decisions=decisions)