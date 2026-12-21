"""
Orchestrate e-commerce support requests with a LangGraph workflow.

The workflow recalls customer context, routes requests to CRM, product
knowledge, or direct/web support agents, combines multi-agent answers, and
saves the conversation to memory. CRM actions use live store data; product
policies and guidance use the knowledge base. An optional MCP factory can
replace local tool dispatchers when an external MCP configuration is supplied.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from loguru import logger
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END

from src.agents.state import AgentState
from src.agents.router import QueryRouter
from src.prompts.agent_prompt import (
    build_admin_agent_prompt,
    build_product_agent_prompt,
    build_direct_agent_prompt,
    build_merge_prompt,
)
from src.memory.memory_schemas import ConversationTurn
from src.infrastructure.observability import (
    observe,
    update_current_trace,
)


@dataclass
class AgentResponse:
    """Customer-facing answer and routing details returned by the agent.

    Attributes:
        answer: Final response shown to the customer.
        route: Primary route selected for the request.
        routes: All routes used for a multi-part request.
        action: CRM action selected by the router, if any.
        tool_output: Combined output returned by the tools.
        memory_context: Conversation or customer context recalled for the turn.
        latency_ms: Total processing time in milliseconds.
    """
    answer: str
    route: str = "direct"
    routes: List[str] = field(default_factory=list)   # all routes taken (multi-route)
    action: Optional[str] = None
    tool_output: str = ""
    memory_context: str = ""
    latency_ms: int = 0


class AgentOrchestrator:
    """Run e-commerce support requests through CRM, RAG, and response agents."""

    def __init__(
        self,
        llm_chat: Any,
        llm_router: Any,
        st_store: Any,
        lt_store: Any,
        recaller: Any,
        distiller: Any,
        crm_tool: Optional[Any] = None,
        rag_tool: Optional[Any] = None,
        web_tool: Optional[Any] = None,
        llm_fast: Optional[Any] = None,
    ) -> None:
        """Create the memory services, tool dispatchers, and workflow.

        Args:
            llm_chat: Language model used to write customer-facing answers.
            llm_router: Language model used to select routes and CRM actions.
            st_store: Store for recent conversation turns.
            lt_store: Store for durable customer facts and preferences.
            recaller: Service that retrieves short- and long-term memory.
            distiller: Service that extracts durable facts from conversations.
            crm_tool: Optional CRM dispatcher for customer, product, order,
                ticket, and return actions.
            rag_tool: Optional knowledge-base search dispatcher.
            web_tool: Optional web-search dispatcher.
            llm_fast: Optional faster answer model; defaults to ``llm_chat``.

        Returns:
            None.
        """
        self.llm_chat = llm_chat
        # Use the main model if no separate fast-response model is supplied.
        self.llm_fast = llm_fast or llm_chat
        self.st_store = st_store
        self.lt_store = lt_store
        self.recaller = recaller
        self.distiller = distiller

        self.crm_tool = crm_tool
        self.rag_tool = rag_tool
        self.web_tool = web_tool

        self.router = QueryRouter(llm_router)
        # RAGTool owns the CAG cache; this graph uses its search dispatcher.
        self.graph = self._build_graph()

    # ── Graph Construction ──────────────────────────────────────────

    def _build_graph(self) -> StateGraph:
        """Build and compile the e-commerce support workflow.

        Topology:
            recall → supervisor → [CRM | product knowledge | direct/web]
                                     → merge responses → save memory → END

        Args:
            None.

        Returns:
            The compiled LangGraph state machine.
        """
        workflow = StateGraph(AgentState)

        # The supervisor dispatches CRM and knowledge-base work to specialists.
        workflow.add_node("recall", self.recall_node)
        workflow.add_node("supervisor", self.supervisor_node)
        workflow.add_node("admin_agent", self.admin_agent_node)
        workflow.add_node("product_agent", self.product_agent_node)
        workflow.add_node("direct_agent", self.direct_agent_node)
        workflow.add_node("merge_responses", self.merge_responses_node)
        workflow.add_node("save_memory", self.store_and_distill_node)

        workflow.set_entry_point("recall")
        workflow.add_edge("recall", "supervisor")

        # A list of destinations enables parallel agents for compound requests.
        workflow.add_conditional_edges(
            "supervisor",
            self.supervisor_routing,
            {
                "admin": "admin_agent",
                "product": "product_agent",
                "direct": "direct_agent"
            }
        )

        # Agent outputs merge before the response is saved to memory.
        workflow.add_edge("admin_agent", "merge_responses")
        workflow.add_edge("product_agent", "merge_responses")
        workflow.add_edge("direct_agent", "merge_responses")

        # Merge → save → end
        workflow.add_edge("merge_responses", "save_memory")
        workflow.add_edge("save_memory", END)

        return workflow.compile()

    # ── Node Implementations ────────────────────────────────────────

    @observe(name="node_recall")
    def recall_node(self, state: AgentState) -> Dict[str, Any]:
        """Load recent conversation turns and customer memory into the state.

        Args:
            state: Current graph state with the latest message and customer IDs.

        Returns:
            State updates containing formatted short-term context and semantic
            facts. If memory retrieval fails, returns a context-unavailable
            message and leaves semantic facts empty.
        """
        user_message = state["messages"][-1].content
        user_id = state["user_id"]
        session_id = state["session_id"]

        try:
            st_turns, lt_facts = self.recaller.recall(
                user_id=user_id,
                session_id=session_id,
                query=user_message
            )
            memory_context = self.recaller.format_context(st_turns)
            semantic_facts = []
            for fact in lt_facts:
                if isinstance(fact, dict):
                    fact_data = fact
                elif hasattr(fact, "to_dict"):
                    fact_data = fact.to_dict()
                else:
                    fact_data = vars(fact)
                semantic_facts.append(
                    {
                        "fact": fact_data.get("text", fact_data.get("fact", "")),
                        "score": float(fact_data.get("score", 0.0)),
                        "tags": fact_data.get("tags", []),
                    }
                )

            return {
                "memory_context": memory_context,
                "semantic_facts": semantic_facts,
            }
        except Exception as exc:
            logger.warning("Recall node failed: {}", exc)
            return {
                "memory_context": "(memory unavailable)",
                "semantic_facts": [],
            }

    @observe(name="node_supervisor")
    def supervisor_node(self, state: AgentState) -> Dict[str, Any]:
        """Classify the customer request and record its route decisions.

        Args:
            state: Current graph state containing the latest message and
                optional recalled customer context.

        Returns:
            State updates with the complete route list and its primary route.
        """
        user_message = state["messages"][-1].content
        memory_context = state.get("memory_context", "")

        # Add durable preferences and history so the router can resolve
        # customer-specific follow-ups without guessing.
        facts = state.get("semantic_facts", [])
        if facts:
            memory_context += "\n=== CUSTOMER MEMORY ===\n"
            for f in facts:
                memory_context += f"- {f.get('fact', '')}\n"

        multi_decision = self.router.route(user_message, memory_context)

        route_decisions = [
            {
                "route": d.route,
                "action": d.action,
                "params": d.params or {},
                "reasoning": d.reasoning,
            }
            for d in multi_decision.decisions
        ]
        if not route_decisions:
            route_decisions = [
                {
                    "route": "direct",
                    "action": None,
                    "params": {},
                    "reasoning": "Router returned no decisions.",
                }
            ]

        return {
            "route_decisions": route_decisions,
            "route_decision": route_decisions[0],
        }

    def supervisor_routing(self, state: AgentState) -> Union[str, List[str]]:
        """Map router outputs to workflow nodes.

        Args:
            state: Current graph state with one or more route decisions.

        Returns:
            One node name for a single route, or a list of node names for
            independent routes that can run in parallel.

        Notes:
            Web search shares the direct-response agent, which invokes the
            web tool only when a ``web_search`` decision is present.
        """
        route_map = {
            "crm": "admin",
            "rag": "product",
            "web_search": "direct",
            "direct": "direct",
        }

        decisions = state.get("route_decisions", [])
        if not decisions:
            return "direct"

        # Map routes to graph nodes, dropping duplicate destinations while
        # preserving the router's order.
        node_names = []
        seen = set()
        for d in decisions:
            node = route_map.get(d.get("route", "direct"), "direct")
            if node not in seen:
                node_names.append(node)
                seen.add(node)

        # LangGraph expects a scalar destination for one node and a list for
        # parallel fan-out.
        if len(node_names) == 1:
            return node_names[0]
        return node_names

    @observe(name="node_admin_agent")
    def admin_agent_node(self, state: AgentState) -> Dict[str, Any]:
        """Run the selected customer, product, order, ticket, or return action.

        Args:
            state: Current graph state containing the CRM route and parameters.

        Returns:
            State updates containing the agent message and its output for the
            merge node.
        """
        decisions = state.get("route_decisions", [])
        crm_decision = next(
            (d for d in decisions if d.get("route") == "crm"),
            state.get("route_decision", {})
        )
        action = crm_decision.get("action", "lookup_customer")
        params = crm_decision.get("params", {})

        system_prompt = build_admin_agent_prompt()

        if not self.crm_tool:
            tool_output = "CRM tool is unavailable."
        else:
            tool_output = self.crm_tool.dispatch(action, params)

        answer = self._generate_agent_response(state, system_prompt, tool_output)

        return {
            "messages": [AIMessage(content=answer)],
            "agent_outputs": [{"route": "crm", "tool_output": tool_output, "answer": answer}],
        }

    @observe(name="node_product_agent")
    def product_agent_node(self, state: AgentState) -> Dict[str, Any]:
        """Search product guidance and store policies in the knowledge base.

        Args:
            state: Current graph state containing the RAG route and context.

        Returns:
            State updates containing the agent message and its output for the
            merge node.
        """
        decisions = state.get("route_decisions", [])
        rag_decision = next(
            (d for d in decisions if d.get("route") == "rag"),
            state.get("route_decision", {})
        )
        params = rag_decision.get("params", {})
        query = (
            params.get("query")
            or params.get("user_query")
            or state["messages"][-1].content
        )

        system_prompt = build_product_agent_prompt()

        # Include relevant customer preferences when available; live product
        # facts still come from CRM rather than long-term memory.
        facts = state.get("semantic_facts", [])
        customer_context = ""
        if facts:
            customer_context += "\n=== CUSTOMER PREFERENCES ===\n"
            for f in facts:
                customer_context += f"- {f.get('fact', '')}\n"

        if not self.rag_tool:
            tool_output = "Product knowledge-base tool is unavailable."
        else:
            tool_output = self.rag_tool.dispatch("search", {"query": query})

        answer = self._generate_agent_response(
            state,
            system_prompt,
            tool_output,
            extra_context=customer_context,
        )

        return {
            "messages": [AIMessage(content=answer)],
            "agent_outputs": [{"route": "rag", "tool_output": tool_output, "answer": answer}],
        }

    @observe(name="node_direct_agent")
    def direct_agent_node(self, state: AgentState) -> Dict[str, Any]:
        """Handle greetings, clarifications, and relevant web searches.

        Args:
            state: Current graph state with the user's message and route list.

        Returns:
            State updates containing the agent message and its output for the
            merge node.
        """
        system_prompt = build_direct_agent_prompt()

        decisions = state.get("route_decisions", [])
        web_decision = next(
            (d for d in decisions if d.get("route") == "web_search"),
            None
        )

        tool_output = ""
        route_label = "direct"
        if web_decision and self.web_tool:
            params = web_decision.get("params", {})
            query = params.get("query", state["messages"][-1].content)
            tool_output = self.web_tool.dispatch("search", {"query": query})
            route_label = "web_search"
        elif web_decision:
            tool_output = "Web-search tool is unavailable."
            route_label = "web_search"

        answer = self._generate_agent_response(
            state,
            system_prompt,
            tool_output,
            use_fast_model=True,
        )

        return {
            "messages": [AIMessage(content=answer)],
            "agent_outputs": [{"route": route_label, "tool_output": tool_output, "answer": answer}],
        }

    @observe(name="node_merge_responses")
    def merge_responses_node(self, state: AgentState) -> Dict[str, Any]:
        """Combine specialist-agent results into the final response.

        Args:
            state: Current graph state containing agent outputs and the
                original customer message.

        Returns:
            State updates containing the final answer and combined tool output.
            A single-agent result is passed through; multiple results are
            combined with the merge prompt and chat model.
        """
        agent_outputs = state.get("agent_outputs", [])

        # A single agent already generated a user-facing answer, so avoid a
        # second model call while still setting the state fields used downstream.
        if len(agent_outputs) == 1:
            return {
                "final_answer": agent_outputs[0].get("answer", ""),
                "tool_output": agent_outputs[0].get("tool_output", ""),
            }

        if not agent_outputs:
            logger.warning("No agent outputs were produced for the request.")
            return {"final_answer": "", "tool_output": ""}

        # Parallel agents can each write to the reducer-backed agent_outputs
        # list. This node is the single writer for final_answer and tool_output.
        logger.info(f"Merging {len(agent_outputs)} agent outputs into unified response")

        user_message = state["messages"][0].content
        memory_context = state.get("memory_context", "")

        # Label each result so the merge model can keep facts attached to the
        # specialist that produced them.
        combined_tool_output = ""
        for out in agent_outputs:
            route = out.get("route", "unknown").upper()
            answer = out.get("answer", "")
            combined_tool_output += f"=== {route} AGENT RESULT ===\n{answer}\n\n"

        system_prompt = build_merge_prompt()

        system_content = (
            f"{system_prompt}\n\n"
            f"=== MEMORY CONTEXT ===\n{memory_context}\n\n"
            f"=== AGENT RESULTS TO MERGE ===\n{combined_tool_output}"
        )

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=user_message),
        ]

        response = self.llm_chat.invoke(messages)
        merged_answer = response.content if hasattr(response, "content") else str(response)

        all_tool_output = "\n---\n".join(
            out.get("tool_output", "") for out in agent_outputs if out.get("tool_output")
        )

        return {
            "final_answer": merged_answer,
            "tool_output": all_tool_output,
            "messages": [AIMessage(content=merged_answer)],
        }

    @observe(name="node_save_memory")
    def store_and_distill_node(self, state: AgentState) -> Dict[str, Any]:
        """Store the completed conversation and distill durable preferences.

        Args:
            state: Final graph state containing the user message, response,
                customer ID, and session ID.

        Returns:
            A state update indicating whether long-term memory was distilled.
        """
        user_message = state["messages"][0].content
        answer = state.get("final_answer") or ""
        user_id = state["user_id"]
        session_id = state["session_id"]

        # The store sets its own creation timestamp, but the schema requires
        # one when constructing each conversation turn.
        now = time.time()
        self.st_store.add(
            user_id,
            session_id,
            ConversationTurn(
                user_id=user_id,
                session_id=session_id,
                role="user",
                content=user_message,
                created_at=now,
            ),
        )
        self.st_store.add(
            user_id,
            session_id,
            ConversationTurn(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                content=answer,
                created_at=now,
            ),
        )

        # Distillation is best-effort so an extraction failure does not undo
        # the already stored conversation.
        try:
            recent = self.st_store.recent(user_id, session_id, k=5)
            if self.distiller.should_distill(recent):
                logger.info(f"Distilling new facts for {user_id}...")
                self.distiller.distill(user_id, recent)
                return {"should_distill": True}
        except Exception as e:
            logger.warning(f"Distillation failed: {e}")

        return {"should_distill": False}

    # ── Core Helpers ──────────────────────────────────────────────

    def _generate_agent_response(
        self,
        state: AgentState,
        system_prompt: str,
        tool_output: str,
        extra_context: str = "",
        use_fast_model: bool = False,
    ) -> str:
        """Generate a customer-facing answer from a specialist's results.

        Args:
            state: Current graph state containing the customer message and
                recalled memory.
            system_prompt: Fully composed system prompt for the specialist.
            tool_output: Result from CRM, RAG, web search, or an empty string.
            extra_context: Optional customer context specific to this agent.
            use_fast_model: Whether to use the configured faster chat model.

        Returns:
            The model's response text.
        """
        user_message = state["messages"][-1].content
        memory_context = state.get("memory_context", "") + extra_context

        system_content = (
            f"{system_prompt}\n\n"
            f"=== MEMORY CONTEXT ===\n{memory_context}\n\n"
            f"=== TOOL OUTPUT ===\n{tool_output}"
        )

        messages = [
            SystemMessage(content=system_content),
            HumanMessage(content=user_message),
        ]

        model = self.llm_fast if use_fast_model else self.llm_chat
        response = model.invoke(messages)
        return response.content if hasattr(response, "content") else str(response)

    # ── Entry Point ───────────────────────────────────────────────

    @observe(name="agent_chat")
    def chat(self, user_message: str, user_id: str, session_id: str) -> AgentResponse:
        """Run the support graph synchronously for one customer message.

        Args:
            user_message: Customer's current message.
            user_id: Customer identifier used to scope memory.
            session_id: Conversation identifier used to scope memory.

        Returns:
            The final answer with route, tool, memory, and latency details.
        """
        t0 = time.time()
        update_current_trace(user_id=user_id, session_id=session_id)

        initial_state = {
            "messages": [HumanMessage(content=user_message)],
            "user_id": user_id,
            "session_id": session_id,
            "agent_outputs": [],
        }

        # Run the LangGraph state machine
        final_state = self.graph.invoke(initial_state)

        latency = int((time.time() - t0) * 1000)

        # Extract all routes taken
        route_decisions = final_state.get("route_decisions", [])
        all_routes = [d.get("route", "direct") for d in route_decisions]
        primary = route_decisions[0] if route_decisions else {"route": "direct"}

        return AgentResponse(
            answer=final_state["final_answer"],
            route=primary.get("route", "direct"),
            routes=all_routes,
            action=primary.get("action"),
            tool_output=final_state.get("tool_output", ""),
            memory_context=final_state.get("memory_context", ""),
            latency_ms=latency
        )

    # ── Async Entry Point (for FastAPI) ──────────────────────────

    async def achat(self, user_message: str, user_id: str, session_id: str) -> AgentResponse:
        """Run the support graph asynchronously for one customer message.

        Args:
            user_message: Customer's current message.
            user_id: Customer identifier used to scope memory.
            session_id: Conversation identifier used to scope memory.

        Returns:
            The final answer with route, tool, memory, and latency details.
        """
        t0 = time.time()
        update_current_trace(user_id=user_id, session_id=session_id)

        initial_state = {
            "messages": [HumanMessage(content=user_message)],
            "user_id": user_id,
            "session_id": session_id,
            "agent_outputs": [],
        }

        # Non-blocking graph execution
        final_state = await self.graph.ainvoke(initial_state)

        latency = int((time.time() - t0) * 1000)

        route_decisions = final_state.get("route_decisions", [])
        all_routes = [d.get("route", "direct") for d in route_decisions]
        primary = route_decisions[0] if route_decisions else {"route": "direct"}

        return AgentResponse(
            answer=final_state["final_answer"],
            route=primary.get("route", "direct"),
            routes=all_routes,
            action=primary.get("action"),
            tool_output=final_state.get("tool_output", ""),
            memory_context=final_state.get("memory_context", ""),
            latency_ms=latency
        )


def build_agent(
                enable_crm: bool = True,
                enable_rag: bool = True,
                enable_web: bool = True,
                ) -> AgentOrchestrator:
    """Create an orchestrator using this project's configured services.

    Args:
        enable_crm: Whether to initialize the SQL-backed CRM tool.
        enable_rag: Whether to initialize the CAG/CRAG knowledge-base tool.
        enable_web: Whether to initialize the Tavily web-search tool.

    Returns:
        An orchestrator with configured language models, memory services,
        and the requested tools.
    """
    from src.infrastructure.llm.llm_provider import chat_llm, extract_llm, router_llm
    from src.memory.short_term_store import ShortTermMemoryStore
    from src.memory.long_term_store import LongTermMemoryStore
    from src.memory.memory_ops import MemoryRecaller, MemoryDistiller
    from src.services.ingest_service.embedder import get_embedder
    from src.utils.config_utils import get_rag_config

    llm_chat = chat_llm(temperature=0)
    llm_router = router_llm(temperature=0)
    llm_extractor = extract_llm(temperature=0)

    embedding_config = get_rag_config()["rag"]["embedding"]
    embedder_options = {
        "provider": embedding_config["provider"],
        "model": embedding_config.get("model"),
        "dimensions": embedding_config.get("dimensions"),
    }

    if embedding_config.get("device") is not None:
        embedder_options["device"] = embedding_config["device"]
    embedder = get_embedder(**embedder_options)

    st_store = ShortTermMemoryStore()
    lt_store = LongTermMemoryStore(embedder)
    recaller = MemoryRecaller(st_store, lt_store)
    distiller = MemoryDistiller(llm_extractor, lt_store)

    crm_tool = None
    if enable_crm:
        try:
            from src.agents.tools.crm_tool import CRMTool
            crm_tool = CRMTool()
            logger.info("CRM tool initialised")
        except Exception as exc:
            logger.warning("CRM tool unavailable: {}", exc)

    rag_tool = None
    if enable_rag:
        try:
            from src.agents.tools.rag_tool import RAGTool
            rag_tool = RAGTool(embedder=embedder, llm=llm_chat)
            logger.info("RAG tool initialised")
        except Exception as exc:
            logger.warning("RAG tool unavailable: {}", exc)

    web_tool = None
    if enable_web:
        try:
            from src.agents.tools.web_search import WebSearchTool
            web_tool = WebSearchTool()
            logger.info("Web search tool initialised")
        except Exception as exc:
            logger.warning("Web search tool unavailable: {}", exc)

    return AgentOrchestrator(
        llm_chat=llm_chat,
        llm_fast=llm_chat,
        llm_router=llm_router,
        st_store=st_store,
        lt_store=lt_store,
        recaller=recaller,
        distiller=distiller,
        crm_tool=crm_tool,
        rag_tool=rag_tool,
        web_tool=web_tool
    )


# ── Optional MCP-backed factory ─────────────────────────────────

def _mcp_invoke_sync(tool: Any, params: Dict[str, Any]) -> str:
    """Invoke an asynchronous MCP tool from a synchronous graph node.

    Args:
        tool: MCP tool exposing an ``ainvoke`` method.
        params: Tool arguments; values set to ``None`` are omitted.

    Returns:
        Plain-text tool output, including text from MCP content blocks.
    """
    import asyncio

    clean = {key: value for key, value in (params or {}).items() if value is not None}
    try:
        loop = asyncio.get_running_loop()
        raw = loop.run_until_complete(tool.ainvoke(clean))
    except RuntimeError:
        raw = asyncio.run(tool.ainvoke(clean))

    # MCP text content is returned as a list of typed blocks.
    if isinstance(raw, list):
        return "\n".join(
            item.get("text", str(item))
            for item in raw
            if isinstance(item, dict)
        ) or str(raw)
    return str(raw)


class _MCPCRMToolAdapter:
    """Adapt MCP CRM tools to the local CRM dispatch interface."""

    _ACTION_TO_TOOL = {
        "lookup_customer": "lookup_customer",
        "search_products": "search_products",
        "get_order_status": "get_order_status",
        "create_support_ticket": "create_support_ticket",
        "create_return_request": "create_return_request",
    }

    def __init__(self, tools_by_name: Dict[str, Any]) -> None:
        """Store discovered MCP tools by their registered names.

        Args:
            tools_by_name: Mapping from MCP tool names to tool objects.

        Returns:
            None.
        """
        self._tools = tools_by_name

    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """Invoke a supported customer/order CRM action.

        Args:
            action: E-commerce CRM action name.
            params: Arguments passed to the matching MCP tool.

        Returns:
            Tool output, or a message describing an unknown action or failure.
        """
        tool_name = self._ACTION_TO_TOOL.get(action)
        if not tool_name or tool_name not in self._tools:
            return (
                f"Unknown or unavailable CRM action via MCP: {action}. "
                f"Available: {list(self._tools.keys())}"
            )
        try:
            return _mcp_invoke_sync(self._tools[tool_name], params)
        except Exception as exc:
            logger.error(f"MCP CRM tool '{tool_name}' failed: {exc}")
            return f"Error calling MCP CRM tool '{tool_name}': {exc}"


class _MCPRAGToolAdapter:
    """Adapt MCP knowledge-base tools to the local RAG dispatch interface."""

    _ACTION_TO_TOOL = {
        "search": "search",
        "cache_stats": "cache_stats",
        "clear_cache": "clear_cache",
    }

    def __init__(self, tools_by_name: Dict[str, Any]) -> None:
        """Store discovered MCP knowledge-base tools.

        Args:
            tools_by_name: Mapping from MCP tool names to tool objects.

        Returns:
            None.
        """
        self._tools = tools_by_name

    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """Search the store knowledge base or run a supported cache action.

        Args:
            action: RAG action name, such as ``"search"``.
            params: Arguments passed to the matching MCP tool.

        Returns:
            Tool output, or a message describing an unknown action or failure.
        """
        tool_name = self._ACTION_TO_TOOL.get(action)
        if not tool_name or tool_name not in self._tools:
            return (
                f"Unknown or unavailable RAG action via MCP: {action}. "
                f"Available: {list(self._ACTION_TO_TOOL.keys())}"
            )
        try:
            return _mcp_invoke_sync(self._tools[tool_name], params)
        except Exception as exc:
            logger.error(f"MCP RAG tool '{tool_name}' failed: {exc}")
            return f"Error calling MCP RAG tool '{tool_name}': {exc}"


class _MCPWebToolAdapter:
    """Adapt an MCP web-search tool to the local web dispatch interface."""

    _ACTION_TO_TOOL = {
        "search": "web_search",
    }

    def __init__(self, tools_by_name: Dict[str, Any]) -> None:
        """Store discovered MCP web-search tools.

        Args:
            tools_by_name: Mapping from MCP tool names to tool objects.

        Returns:
            None.
        """
        self._tools = tools_by_name

    def dispatch(self, action: str, params: Dict[str, Any]) -> str:
        """Run the requested web-search action.

        Args:
            action: Supported web action, currently ``"search"``.
            params: Search arguments passed to the MCP tool.

        Returns:
            Tool output, or a message describing an unknown action or failure.
        """
        tool_name = self._ACTION_TO_TOOL.get(action)
        if not tool_name or tool_name not in self._tools:
            return (
                f"Unknown or unavailable web action via MCP: {action}. "
                f"Available: {list(self._ACTION_TO_TOOL.keys())}"
            )
        try:
            return _mcp_invoke_sync(self._tools[tool_name], params)
        except Exception as exc:
            logger.error(f"MCP Web tool '{tool_name}' failed: {exc}")
            return f"Error calling MCP Web tool '{tool_name}': {exc}"


async def build_agent_mcp(
    server_config: Dict[str, Any],
) -> AgentOrchestrator:
    """Create the orchestrator with CRM, knowledge, and web tools via MCP.

    Args:
        server_config: MCP server configuration accepted by
            ``MultiServerMCPClient``. MCP tools must use the names expected by
            the adapters in this module.

    Returns:
        An orchestrator attached to the MCP client and discovered tools.

    Raises:
        ImportError: If the optional MCP client package is not installed.
    """
    from src.infrastructure.llm.llm_provider import chat_llm, extract_llm, router_llm
    from src.memory.short_term_store import ShortTermMemoryStore
    from src.memory.long_term_store import LongTermMemoryStore
    from src.memory.memory_ops import MemoryRecaller, MemoryDistiller
    from src.services.ingest_service.embedder import get_embedder
    from src.utils.config_utils import get_rag_config
    from langchain_mcp_adapters.client import MultiServerMCPClient

    llm_chat = chat_llm(temperature=0)
    llm_router = router_llm(temperature=0)
    llm_extractor = extract_llm(temperature=0)
    embedding_config = get_rag_config()["rag"]["embedding"]
    embedder_options = {
        "provider": embedding_config["provider"],
        "model": embedding_config.get("model"),
        "dimensions": embedding_config.get("dimensions"),
    }
    if embedding_config.get("device") is not None:
        embedder_options["device"] = embedding_config["device"]
    embedder = get_embedder(**embedder_options)

    st_store = ShortTermMemoryStore()
    lt_store = LongTermMemoryStore(embedder)
    recaller = MemoryRecaller(st_store, lt_store)
    distiller = MemoryDistiller(llm_extractor, lt_store)

    # Load tool implementations exposed by the caller's MCP servers.
    logger.info(f"Connecting to MCP servers: {list(server_config.keys())}")
    mcp_client = MultiServerMCPClient(server_config)

    all_tools = await mcp_client.get_tools()
    tools_by_name = {t.name: t for t in all_tools}
    logger.info(f"Loaded {len(all_tools)} tools via MCP: {list(tools_by_name.keys())}")

    # ── Wrap MCP tools in adapters expected by the graph nodes ──
    crm_tool = _MCPCRMToolAdapter(tools_by_name)
    logger.info("CRM tool connected through MCP")

    rag_tool = _MCPRAGToolAdapter(tools_by_name)
    logger.info("Knowledge-base tool connected through MCP")

    web_tool = _MCPWebToolAdapter(tools_by_name)
    logger.info("Web-search tool connected through MCP")

    orchestrator = AgentOrchestrator(
        llm_chat=llm_chat,
        llm_router=llm_router,
        st_store=st_store,
        lt_store=lt_store,
        recaller=recaller,
        distiller=distiller,
        crm_tool=crm_tool,
        rag_tool=rag_tool,
        web_tool=web_tool,
    )

    # Attach the client so callers can reach extra MCP tools (e.g. memory, postgres)
    # and so it can be cleanly shut down at process exit.
    orchestrator.mcp_client = mcp_client
    orchestrator.mcp_tools = tools_by_name

    return orchestrator
