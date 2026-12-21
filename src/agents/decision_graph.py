"""
Define shared state and a guardrail node for the e-commerce decision flow.

The module describes data passed between decision stages, measures elapsed
time, retrieves an optional event callback, and provides an async LangGraph
node factory for classifying a customer message.
"""
from __future__ import annotations

import time
from loguru import logger

from typing import Any, Awaitable, Callable, Dict, Literal, Optional, TypedDict
from langchain_core.runnables import RunnableConfig
from src.agents.guardrails import GuardrailVerdict, Guardrail
from src.agents.router import MultiRouteDecision

DecisionVerdict = Literal["out_of_scope", "cache_hit", "proceed"]
EmitFn = Callable[[Dict[str, Any]], Awaitable[None]]


class DecisionState(TypedDict, total=False):
    """
    Optional fields shared by the decision-flow stages.

    ``total=False`` allows each LangGraph stage to return only the fields it
    updates instead of rebuilding the entire state.
    """

    # Original customer input and context passed to the router.
    message: str
    router_context: str

    # Results from the guardrail, router, and cache checks.
    guardrail: GuardrailVerdict
    decision: MultiRouteDecision
    cag_hit: Optional[Dict[str, Any]]

    # Elapsed time for each decision stage, in milliseconds.
    guardrail_ms: int
    route_ms: int
    cag_ms: int

    # Overall outcome and the selected primary route.
    verdict: DecisionVerdict
    primary_route: str


def _ms(t0: float) -> int:
    """
    Return elapsed time since ``t0`` in milliseconds.

    Args:
        t0: Start time previously captured with ``time.perf_counter()``.

    Returns:
        Elapsed milliseconds as an integer.
    """
    return int((time.perf_counter() - t0) * 1000)


def _emit_from_config(config: Optional[RunnableConfig]) -> EmitFn:
    """
    Get the event callback from runnable configuration, if provided.

    Args:
        config: LangChain runnable configuration that may contain an ``emit``
            callback under its ``configurable`` values.

    Returns:
        The configured asynchronous callback, or a no-op callback when none
        was supplied.
    """
    if config and (cfg := config.get("configurable")):
        fn = cfg.get("emit")
        if fn is not None:
            return fn

    async def _noop(_: Dict[str, Any]) -> None:
        """
        Ignore an event when no callback was configured.

        Args:
            _: Event payload that would otherwise be emitted.

        Returns:
            None.
        """
        return None

    return _noop


def _stage_label_safe(stage: str) -> str:
    """
    Get a display label for a decision stage, with a readable fallback.

    Args:
        stage: Internal stage name, such as ``"guardrail"``.

    Returns:
        The configured display label when available, otherwise the stage name
        with underscores replaced by spaces and its first letter capitalized.
    """
    try:
        from api.event_labels import stage_label # implement later by myself
        return stage_label(stage)
    except Exception:
        return stage.replace("_", " ").capitalize()

def make_guardrail_node(guardrail: Guardrail):
    """
    Create an async LangGraph node that classifies a customer message.

    Args:
        guardrail: Guardrail instance used to classify the state's ``message``.

    Returns:
        An async node that emits stage events and returns the guardrail verdict
        and elapsed time. If classification raises an error, the node defaults
        to ``"in_scope"``.
    """
    async def guardrail_node(
                            state: DecisionState, 
                            config: Optional[RunnableConfig] = None
                            ) -> Dict[str, Any]:
        """
        Classify the message and return this stage's state updates.

        Args:
            state: Decision state containing the customer ``message``.
            config: Optional LangChain configuration containing an ``emit``
                callback under ``configurable``.

        Returns:
            A partial state containing the ``guardrail`` verdict and
            ``guardrail_ms`` duration.
        """
        emit = _emit_from_config(config)
        t0 = time.perf_counter()
        await emit({"type": "stage_start", "stage": "guardrail",
                    "label": _stage_label_safe("guardrail")})
        try:
            verdict = await guardrail.aclassify(state["message"])
        except Exception as exc:
            logger.warning("Guardrail node failed (defaulting in_scope): {}", exc)
            verdict = "in_scope"
        ms = _ms(t0)
        await emit({"type": "stage_done", "stage": "guardrail", "ms": ms,
                    "detail": {"verdict": verdict}})
        return {"guardrail": verdict, "guardrail_ms": ms}

    return guardrail_node