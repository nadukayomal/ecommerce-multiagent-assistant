
"""
Memory prompts for the E-commerce Customer Support Agent.

Prompts are fetched from LangFuse at runtime.
Local fallbacks ensure the system works without LangFuse.
"""

from src.infrastructure.observability import fetch_prompt


# LangFuse prompt names
LANGFUSE_PROMPT_NAMES = {
    "distill_system": "ecommerce-distill-system",
    "distill_user": "ecommerce-distill-user",
    "recall_system": "ecommerce-recall-system",
    "recall_user": "ecommerce-recall-user",
}


# ==============================
# Distillation Prompts
# ==============================

_DISTILL_SYSTEM_FALLBACK = """\
You extract useful long-term memories from customer conversations.

Extract:
- Customer preferences and shopping habits.
- Frequently mentioned products or categories.
- Communication preferences.
- Important support history and unresolved issues.
- Explicit instructions such as remember, always, or never.

Skip greetings, temporary details, and irrelevant conversation.

Return a JSON array:
[
  {
    "text": "Customer prefers email updates for orders",
    "tags": ["preference", "communication"],
    "has_reminder": false,
    "time_info": null
  }
]

Rules:
- One concise fact per item.
- Maximum 10 facts.
- Use 2-4 relevant tags.
- Never invent customer information.
- Exclude passwords, payment credentials, and sensitive data.
- Set has_reminder and time_info only for explicit reminder requests.
- Return valid JSON only.
"""

_DISTILL_USER_FALLBACK = """\
Extract important customer memories from this conversation:

{conversation}

Return a JSON array.
"""


# ==============================
# Recall Prompts
# ==============================

_RECALL_SYSTEM_FALLBACK = """\
You retrieve relevant customer memories for an e-commerce support agent.

Prioritize information related to the current query.
Use short-term context for recent conversations and long-term
facts for customer preferences and history.

Ignore unrelated or outdated information.
Never treat missing information as fact.

Return concise memory context suitable for the AI agent.
"""

_RECALL_USER_FALLBACK = """\
Retrieve relevant memories for this customer query.

QUERY:
{query}

RECENT CONVERSATION:
{st_context}

LONG-TERM MEMORIES:
{lt_facts}

Return only relevant information in a concise format.
"""


# ==============================
# Prompt Builders
# ==============================

def build_distill_prompt(turns: list) -> tuple[str, str]:
    """Build distillation prompts using LangFuse or local fallbacks."""

    conversation = format_conversation_for_distill(turns)

    system_prompt = fetch_prompt(
        LANGFUSE_PROMPT_NAMES["distill_system"],
        fallback=_DISTILL_SYSTEM_FALLBACK,
    )

    user_prompt = fetch_prompt(
        LANGFUSE_PROMPT_NAMES["distill_user"],
        fallback=_DISTILL_USER_FALLBACK,
        conversation=conversation,
    )

    return system_prompt, user_prompt


def build_recall_prompt(
    query: str, st_turns: list, lt_facts: list
) -> tuple[str, str]:
    """Build recall prompts using LangFuse or local fallbacks."""

    system_prompt = fetch_prompt(
        LANGFUSE_PROMPT_NAMES["recall_system"],
        fallback=_RECALL_SYSTEM_FALLBACK,
    )

    user_prompt = fetch_prompt(
        LANGFUSE_PROMPT_NAMES["recall_user"],
        fallback=_RECALL_USER_FALLBACK,
        query=query,
        st_context=format_st_context(st_turns),
        lt_facts=format_lt_facts(lt_facts),
    )

    return system_prompt, user_prompt


# ==============================
# Formatting Helpers
# ==============================

def format_conversation_for_distill(turns: list) -> str:
    """Format conversation turns for memory extraction."""

    return "\n".join(
        f"{turn.role.capitalize()}: {turn.content}"
        for turn in turns
    )


def format_st_context(turns: list) -> str:
    """Format recent conversation history."""

    if not turns:
        return "(No recent conversation)"

    return "\n".join(
        f"[{turn.role.capitalize()}] {turn.content[:200]}"
        for turn in turns
    )


def format_lt_facts(facts: list) -> str:
    """Format long-term customer memories."""

    if not facts:
        return "(No long-term memories)"

    return "\n".join(
        f"{i}. {fact.text} [{', '.join(fact.tags)}]"
        for i, fact in enumerate(facts, 1)
    )


def format_procedures(procedures: list) -> str:
    """Format customer-support workflows for agent context."""

    if not procedures:
        return "(No relevant procedures)"

    lines = []

    for i, proc in enumerate(procedures, 1):
        lines.append(f"{i}. {proc.name}: {proc.description}")

        if proc.context_when:
            lines.append(f"When to use: {proc.context_when}")

        for step in proc.steps:
            action = step.get("action", "")
            desc = step.get("description", "")
            lines.append(f"  - {action}: {desc}" if action else f"  - {desc}")

        if proc.conditions:
            lines.append(f"Conditions: {proc.conditions}")

    return "\n".join(lines)
