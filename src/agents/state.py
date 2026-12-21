"""Define the typed state shared by e-commerce customer-support agents.

The state carries customer messages and session context through memory recall,
request routing, CRM or knowledge-base work, response merging, and memory
updates. Reducers combine conversation messages and parallel-agent results.
"""

import operator

from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired, TypedDict


RouteName = Literal["crm", "rag", "web_search", "direct"]


class SemanticFact(TypedDict):
    """A durable customer fact or preference retrieved from memory."""

    fact: str
    score: float
    tags: list[str]


class RouteDecisionData(TypedDict):
    """A route and the parameters selected for one customer intent."""

    route: RouteName
    action: str | None
    params: dict[str, Any]
    reasoning: str
    confidence: NotRequired[float]


class AgentOutput(TypedDict):
    """The answer and tool result produced by one support agent."""

    route: RouteName
    tool_output: str
    answer: str


class AgentState(TypedDict):
    """Partial updates shared by the LangGraph customer-support workflow.

    The initial invocation supplies ``messages``, ``user_id``, ``session_id``,
    and ``agent_outputs``. Other keys are added by the stages that produce them.
    """

    # Messages are appended/merged rather than replaced between graph stages.
    messages: Annotated[list[AnyMessage], add_messages]

    # Customer identity and conversation scope for memory operations.
    user_id: str
    session_id: str

    # Recent conversation text and durable preferences/facts for personalization.
    memory_context: NotRequired[str]
    semantic_facts: NotRequired[list[SemanticFact]]

    # Routing decisions produced by the supervisor.
    route_decision: NotRequired[RouteDecisionData]
    route_decisions: NotRequired[list[RouteDecisionData]]

    # Tool evidence and the final customer-facing response.
    tool_output: NotRequired[str]
    final_answer: NotRequired[str]

    # Parallel agents append their results; the reducer combines them at fan-in.
    agent_outputs: Annotated[list[AgentOutput], operator.add]

    # Set by the memory stage when durable facts were extracted.
    should_distill: NotRequired[bool]