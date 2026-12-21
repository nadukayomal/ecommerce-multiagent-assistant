"""
Expose the e-commerce agent's four memory types through FastMCP.

The tools cover short-term conversation turns, semantic customer facts,
episodic support conversations, and reusable support procedures. Memory is
supplementary context; live order, payment, shipment, and return status must
always come from the CRM. Bind the supplied customer identity to an
authenticated customer before exposing these tools to untrusted clients.

Run from the repository root with ``python -m src.mcp.memory_server``.
"""

import time
import uuid
from typing import Any, Literal

from loguru import logger
from mcp.server.fastmcp import FastMCP

from src.memory.episodic_store import EpisodicMemoryStore
from src.memory.long_term_store import LongTermMemoryStore
from src.memory.memory_schemas import ConversationTurn, Episode, MemoryFact
from src.memory.procedural_store import ProceduralMemoryStore
from src.memory.short_term_store import ShortTermMemoryStore
from src.services.ingest_service.embedder import BaseEmbedder, get_embedder
from src.utils.config_utils import get_rag_config


_EMBEDDING_CONFIG = get_rag_config()["rag"]["embedding"]

mcp = FastMCP("ecommerce-customer-memory")

_short_term_store: ShortTermMemoryStore | None = None
_long_term_store: LongTermMemoryStore | None = None
_episodic_store: EpisodicMemoryStore | None = None
_procedural_store: ProceduralMemoryStore | None = None
_embedder: BaseEmbedder | None = None


def _get_embedder() -> BaseEmbedder:
    """
    Create and return the configured shared embedding provider.

    Returns:
        The embedding provider configured in ``config/rag.yaml``.
    """
    global _embedder
    if _embedder is None:
        _embedder = get_embedder(
            provider=_EMBEDDING_CONFIG["provider"],
            model=_EMBEDDING_CONFIG["model"],
            dimensions=_EMBEDDING_CONFIG["dimensions"],
        )
    return _embedder


def _init_stores() -> tuple[ShortTermMemoryStore, LongTermMemoryStore]:
    """
    Create and return the shared short-term and long-term stores.

    Returns:
        The initialized conversation and semantic memory stores.
    """
    global _short_term_store, _long_term_store
    if _short_term_store is None or _long_term_store is None:
        logger.info("Initializing e-commerce memory stores for MCP.")
        _short_term_store = ShortTermMemoryStore()
        _long_term_store = LongTermMemoryStore(_get_embedder())
    return _short_term_store, _long_term_store


def _get_episodic_store() -> EpisodicMemoryStore:
    """
    Create and return the episodic conversation store.

    Returns:
        The initialized episodic memory store.
    """
    global _episodic_store
    if _episodic_store is None:
        _episodic_store = EpisodicMemoryStore(_get_embedder())
    return _episodic_store


def _get_procedural_store() -> ProceduralMemoryStore:
    """
    Create and return the reusable support-procedure store.

    Returns:
        The initialized procedural memory store.
    """
    global _procedural_store
    if _procedural_store is None:
        _procedural_store = ProceduralMemoryStore()
    return _procedural_store


@mcp.tool()
def recall_context(
    user_id: str,
    session_id: str,
    query: str,
    k_st: int = 6,
    k_lt: int = 5,
    similarity_threshold: float = 0.75,
) -> str:
    """Retrieve recent chat turns and relevant durable customer facts.

    Args:
        user_id: Customer/user identifier that owns the conversation.
        session_id: Current conversation session identifier.
        query: Current support question used to find relevant facts.
        k_st: Maximum recent conversation turns to include.
        k_lt: Maximum relevant long-term facts to include.
        similarity_threshold: Minimum semantic similarity from 0 to 1.

    Returns:
        Formatted recent conversation and matching customer facts, or a
        message indicating that no memory was found.
    """
    if not query.strip():
        raise ValueError("The memory search query cannot be empty.")
    if k_st <= 0 or k_lt <= 0:
        raise ValueError("Memory result limits must be greater than zero.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1.")

    short_term, long_term = _init_stores()
    turns = short_term.recent(user_id, session_id, k=k_st)
    facts = long_term.query(
        customer_id=user_id,
        query_text=query,
        k=k_lt,
        threshold=similarity_threshold,
    )

    sections = []
    if turns:
        sections.append(
            "=== RECENT CONVERSATION ===\n"
            + "\n".join(f"{turn.role}: {turn.content}" for turn in turns)
        )
    if facts:
        sections.append(
            "=== CUSTOMER FACTS ===\n"
            + "\n".join(f"- {fact.text}" for fact in facts)
        )
    return "\n\n".join(sections) if sections else "(no memory found)"


@mcp.tool()
def get_recent_turns(user_id: str, session_id: str, k: int = 10) -> str:
    """
    Fetch recent conversation turns for one customer session.

    Args:
        user_id: Customer/user identifier that owns the conversation.
        session_id: Conversation session identifier.
        k: Maximum number of recent turns to return.

    Returns:
        The turns in chronological order, or a message if none exist.
    """
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    short_term, _ = _init_stores()
    turns = short_term.recent(user_id, session_id, k=k)
    if not turns:
        return "(no recent turns)"
    return "\n".join(f"{turn.role}: {turn.content}" for turn in turns)


@mcp.tool()
def add_turn(
    user_id: str,
    session_id: str,
    role: Literal["user", "assistant", "system", "tool"],
    content: str,
    ) -> str:
    """
    Append a customer or assistant message to short-term memory.

    Args:
        user_id: Customer/user identifier that owns the conversation.
        session_id: Conversation session identifier.
        role: Message role: user, assistant, system, or tool.
        content: Message text to store.

    Returns:
        A confirmation identifying the stored session.
    """
    if not content.strip():
        raise ValueError("Conversation content cannot be empty.")

    short_term, _ = _init_stores()
    turn = ConversationTurn(
        user_id=user_id,
        session_id=session_id,
        role=role,
        content=content,
        created_at=time.time(),
    )
    short_term.add(user_id, session_id, turn)
    return f"Stored {role} turn for session {session_id}."


@mcp.tool()
def search_facts(
    user_id: str,
    query: str,
    k: int = 5,
    similarity_threshold: float = 0.75,
    ) -> str:
    """Search durable customer preferences and support-relevant facts.

    Args:
        user_id: Customer/user identifier that owns the facts.
        query: Text describing the facts to find.
        k: Maximum number of facts to return.
        similarity_threshold: Minimum semantic similarity from 0 to 1.

    Returns:
        Matching facts in relevance order, or a message if none match.
    """
    if not query.strip():
        raise ValueError("The memory search query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1.")

    _, long_term = _init_stores()
    facts = long_term.query(
        customer_id=user_id,
        query_text=query,
        k=k,
        threshold=similarity_threshold,
    )
    if not facts:
        return "(no matching facts)"
    return "\n".join(f"- {fact.text}" for fact in facts)


@mcp.tool()
def store_fact(
    user_id: str,
    text: str,
    tags: list[str] | None = None,
    ) -> str:
    """
    Store a durable customer preference or support-relevant fact.

    Do not store passwords, authentication secrets, full payment-card
    numbers, or other sensitive payment credentials.

    Args:
        user_id: Customer/user identifier that owns the fact.
        text: Customer preference or other useful support context.
        tags: Optional labels for organizing the fact.

    Returns:
        A confirmation containing the stored fact identifier.
    """
    if not text.strip():
        raise ValueError("Fact text cannot be empty.")

    _, long_term = _init_stores()
    now = time.time()
    fact = MemoryFact(
        id=str(uuid.uuid4()),
        user_id=user_id,
        customer_id=user_id,
        text=text,
        score=1.0,
        tags=tags or [],
        created_at=now,
        last_used_at=now,
    )
    long_term.upsert([fact])
    return f"Stored customer memory fact {fact.id}."


@mcp.tool()
def list_facts(user_id: str) -> str:
    """List durable facts stored for a customer.

    Args:
        user_id: Customer/user identifier that owns the facts.

    Returns:
        The customer's stored facts, or a message if none exist.
    """
    _, long_term = _init_stores()
    facts = long_term.get_all_facts(user_id)
    if not facts:
        return "(no facts stored)"
    return "\n".join(
        f"- [{fact.id[:8] if fact.id else 'no-id'}] {fact.text}"
        for fact in facts
    )


@mcp.tool()
def store_episode(
    user_id: str,
    session_id: str,
    summary: str,
    start_at: float,
    end_at: float,
    turns: list[dict[str, Any]],
    topic_tags: list[str] | None = None,
) -> str:
    """Save a completed customer-support conversation for later recall.

    Args:
        user_id: Customer/user identifier that owns the episode.
        session_id: Identifier of the completed support conversation.
        summary: Concise summary of the customer issue and resolution.
        start_at: Conversation start time as a Unix timestamp.
        end_at: Conversation end time as a Unix timestamp.
        turns: Conversation messages with ``role``, ``content``, and
            optional ``created_at`` values.
        topic_tags: Optional labels such as orders, shipping, or returns.

    Returns:
        A confirmation containing the stored episode identifier.
    """
    if not summary.strip():
        raise ValueError("Episode summary cannot be empty.")
    if start_at > end_at:
        raise ValueError("start_at must not be later than end_at.")

    valid_roles = {"user", "assistant", "system", "tool"}
    episode_turns = []
    for turn_data in turns:
        role = turn_data.get("role")
        content = turn_data.get("content")
        if role not in valid_roles:
            raise ValueError(f"Unsupported conversation role: {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Each episode turn must have non-empty content.")
        episode_turns.append(
            ConversationTurn(
                user_id=user_id,
                session_id=session_id,
                role=role,
                content=content,
                created_at=float(turn_data.get("created_at", time.time())),
            )
        )

    episode = Episode(
        id=str(uuid.uuid4()),
        user_id=user_id,
        customer_id=user_id,
        session_id=session_id,
        summary=summary,
        topic_tags=topic_tags or [],
        start_at=start_at,
        end_at=end_at,
        turn_count=len(episode_turns),
        turns=episode_turns,
    )
    _get_episodic_store().store_episode(episode)
    return f"Stored support episode {episode.id}."


@mcp.tool()
def search_episodes(
    user_id: str,
    query: str,
    k: int = 3,
    similarity_threshold: float = 0.5,
    ) -> str:
    """
    Find relevant past support conversations for a customer.

    Args:
        user_id: Customer/user identifier whose episodes may be searched.
        query: Description of the past interaction to find.
        k: Maximum number of episodes to return.
        similarity_threshold: Minimum semantic similarity from 0 to 1.

    Returns:
        Matching episode summaries and topic tags, or a no-match message.
    """
    if not query.strip():
        raise ValueError("The episode search query cannot be empty.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1.")

    episodes = _get_episodic_store().query_episodes(
        customer_id=user_id,
        query=query,
        k=k,
        threshold=similarity_threshold,
    )
    if not episodes:
        return "(no matching support conversations)"
    return "\n\n".join(
        f"- {episode.summary}"
        + (f" [Topics: {', '.join(episode.topic_tags)}]" if episode.topic_tags else "")
        for episode in episodes
    )


@mcp.tool()
def search_procedures(
    query: str,
    top_k: int = 3,
    similarity_threshold: float = 0.3,
    category: str | None = None,
) -> str:
    """Find reusable support workflows relevant to a customer request.

    Args:
        query: Support task or request to match against procedures.
        top_k: Maximum number of procedures to return.
        similarity_threshold: Minimum semantic similarity from 0 to 1.
        category: Optional workflow category, such as returns or shipping.

    Returns:
        Matching procedure steps and relevance scores, or a no-match message.
    """
    if not query.strip():
        raise ValueError("The procedure search query cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1.")

    procedures = _get_procedural_store().query_procedures(
        query_text=query,
        top_k=top_k,
        threshold=similarity_threshold,
        category=category,
    )
    if not procedures:
        return "(no matching support procedures)"
    return "\n\n".join(
        f"{procedure.format_steps()}\nRelevance: {procedure.similarity or 0.0:.3f}"
        for procedure in procedures
    )


@mcp.tool()
def get_procedure(name: str) -> str:
    """Retrieve an active support workflow by its exact name.

    Args:
        name: Exact name of the support procedure.

    Returns:
        The procedure's description and steps, or a no-match message.
    """
    if not name.strip():
        raise ValueError("Procedure name cannot be empty.")
    procedure = _get_procedural_store().get_procedure_by_name(name)
    if procedure is None:
        return "(no active procedure found)"
    return procedure.format_steps()


if __name__ == "__main__":
    logger.info("Starting the e-commerce customer memory MCP server over stdio.")
    mcp.run()
