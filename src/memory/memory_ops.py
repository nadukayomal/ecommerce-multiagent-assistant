
"""
Memory operations for the e-commerce Customer Support AI Agent.

This module coordinates three core memory operations:

1. Distillation (write path)
   Extract durable, useful customer facts from conversation turns and
   store them in long-term memory.

2. Recall (read path)
   Retrieve recent conversation turns and relevant long-term customer
   facts, then apply a token budget before passing them to the LLM.

3. Forget (cleanup path)
   Soft-delete individual customer facts and periodically update memory
   scores and prune expired or low-value facts.

Important design boundaries:
- Short-term memory stores recent conversation turns.
- Long-term memory stores durable customer preferences and context.
- Episodic memory stores summaries of previous conversations.
- Procedural memory stores reusable business workflows.
- CRM tools remain the source of truth for orders, payments, shipments,
  returns, refunds, and support tickets.

This module does not directly execute CRM operations.
"""

import json
import time
import uuid

from typing import Any, Dict, List, Optional, Tuple

import tiktoken

from loguru import logger

from src.memory.memory_schemas import ConversationTurn, MemoryFact
from src.prompts.memory_prompt import build_distill_prompt
from src.memory.memory_policy import score_memory_fact, dedupe_facts

from src.infrastructure.observability import (
    observe,
    update_current_observation,
)

LT_SIM_THRESHOLD = 0.75


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _extract_response_content(response: Any) -> str:
    """
    Extract text content from an LLM response.

    Supports common LangChain-style responses, where the generated text
    is available through the response.content attribute.

    Args:
        response: Response returned by the configured LLM.

    Returns:
        Generated response as a string.

    Raises:
        ValueError: If the response does not contain usable text.
    """
    content = (
        response.content
        if hasattr(response, "content")
        else str(response)
    )

    if not isinstance(content, str) or not content.strip():
        raise ValueError("The LLM returned an empty response.")

    return content.strip()


def _parse_json_response(content: str) -> List[Dict[str, Any]]:
    """
    Parse the JSON containing extracted customer facts.

    The LLM is expected to return either:
        [
            {"text": "...", "tags": ["preference"]}
        ]

    Or:
        {
            "facts": [
                {"text": "...", "tags": ["preference"]}
            ]
        }

    Markdown JSON code fences are removed before parsing.

    Args:
        content: Raw text returned by the LLM.

    Returns:
        A list of extracted fact dictionaries.

    Raises:
        ValueError: If the response is not a valid JSON fact collection.
    """
    content = content.strip()

    # Remove Markdown code fences if the LLM includes them.
    if content.startswith("```"):
        lines = content.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Could not parse distillation response as JSON: {exc}"
        ) from exc

    # Support both a direct list and a {"facts": [...]} response.
    if isinstance(parsed, dict):
        parsed = parsed.get("facts", [])

    if not isinstance(parsed, list):
        raise ValueError(
            "Distillation output must be a JSON list or an object "
            "containing a 'facts' list."
        )

    return [
        item for item in parsed
        if isinstance(item, dict)
    ]


def _extract_token_usage(response: Any) -> Dict[str, int]:
    """
    Extract token usage information from an LLM response when available.

    Different LLM providers expose usage information using different
    metadata keys. This helper supports common LangChain response
    metadata formats.

    Args:
        response: LLM response object.

    Returns:
        Dictionary containing input, output, and total token counts.
        Missing values default to zero.
    """
    metadata = getattr(response, "response_metadata", None) or {}

    usage = (
        metadata.get("token_usage")
        or metadata.get("usage")
        or {}
    )

    if not isinstance(usage, dict):
        return {}

    input_tokens = usage.get(
        "prompt_tokens",
        usage.get("input_tokens", 0),
    )

    output_tokens = usage.get(
        "completion_tokens",
        usage.get("output_tokens", 0),
    )

    total_tokens = usage.get(
        "total_tokens",
        input_tokens + output_tokens,
    )

    return {
        "input": int(input_tokens or 0),
        "output": int(output_tokens or 0),
        "total": int(total_tokens or 0),
    }


def _normalise_tags(tags: Any) -> List[str]:
    """
    Validate and normalize memory tags.

    Tags are used to organize customer facts, for example:
        - preference
        - communication
        - product_interest
        - shopping_preference

    Args:
        tags: Tags returned by the distillation LLM.

    Returns:
        A list of unique, lowercase tag strings.
    """
    if not isinstance(tags, list):
        return []

    normalized = []

    for tag in tags:
        if isinstance(tag, str) and tag.strip():
            value = tag.strip().lower()

            if value not in normalized:
                normalized.append(value)

    return normalized


# ===========================================================================
# 1. MEMORY DISTILLER — WRITE PATH
# ===========================================================================


class MemoryDistiller:
    """
    Extract durable customer information from conversations.

    The distiller analyzes conversation turns and identifies information
    that may improve future customer-support interactions.

    Examples of useful long-term facts:
        - The customer prefers email notifications.
        - The customer usually shops for computer accessories.
        - The customer prefers budget-friendly products.
        - The customer prefers concise explanations.
        - The customer prefers delivery updates through WhatsApp.

    Information that should NOT be stored as ordinary long-term facts:
        - Current order status.
        - Current payment status.
        - Current shipment location.
        - Temporary delivery estimates.
        - Credit-card numbers, passwords, or authentication secrets.
        - Unverified assumptions about the customer.

    Current transactional information must be retrieved from CRM tools.

    Attributes:
        llm: Configured LangChain-compatible language model.
        lt_store: Long-term memory store.
    """

    def __init__(self, llm, lt_store):
        """
        Initialize the memory distiller.

        Args:
            llm: Language model used to identify durable customer facts.
            lt_store: LongTermMemoryStore instance used to save facts.
        """
        self.llm = llm
        self.lt_store = lt_store

    def should_distill(
        self,
        turns: List[ConversationTurn],
    ) -> bool:
        """
        Determine whether a conversation should be distilled.

        Distillation is triggered when:
            1. There are at least five conversation turns.
            2. A user message explicitly expresses a durable preference
               or asks the assistant to remember something.

        Checking user messages avoids triggering distillation merely
        because the assistant used a keyword in its own response.

        Args:
            turns: Conversation turns from the current session.

        Returns:
            True if distillation should be attempted; otherwise False.
        """
        if not turns:
            return False

        if len(turns) >= 5:
            return True

        memory_keywords = [
            "remember",
            "from now on",
            "remind me",
            "always",
            "never",
            "i prefer",
            "my preference",
            "please save",
        ]

        for turn in turns:
            if getattr(turn, "role", None) != "user":
                continue

            content = (turn.content or "").lower()

            if any(
                keyword in content
                for keyword in memory_keywords
            ):
                return True

        return False

    @observe(
        name="distill_customer_facts",
        as_type="generation",
    )
    def distill(
        self,
        customer_id: str,
        turns: List[ConversationTurn],
    ) -> List[MemoryFact]:
        """
        Extract and save durable facts for an e-commerce customer.

        Workflow:
            1. Validate the customer and conversation.
            2. Build the distillation prompt.
            3. Ask the LLM to extract useful customer facts.
            4. Parse the LLM's JSON response.
            5. Validate the extracted facts.
            6. Calculate initial memory scores.
            7. Deduplicate similar facts.
            8. Save the resulting facts to long-term memory.
            9. Record execution information in Langfuse.

        Args:
            customer_id: CRM customer identifier associated with the
                authenticated conversation.
            turns: Conversation turns to analyze.

        Returns:
            List of MemoryFact objects that were prepared for storage.

        Notes:
            The MemoryFact schema is expected to use customer_id rather
            than user_id.

            The distillation prompt should instruct the LLM to extract
            only durable, customer-provided information. It should not
            extract transactional facts or sensitive credentials.
        """
        if not customer_id:
            logger.warning(
                "Cannot distill customer memories without customer_id."
            )
            return []

        if not turns:
            return []

        try:
            system_prompt, user_prompt = build_distill_prompt(turns)

            update_current_observation(
                input=user_prompt[:1000],
                model=self._model_name(),
            )

            # Ask the LLM to identify useful long-term customer facts.
            response = self.llm.invoke([
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ])

            content = _extract_response_content(response)

            # Capture provider token usage if available.
            usage = _extract_token_usage(response)

            # Convert the generated JSON into Python dictionaries.
            facts_data = _parse_json_response(content)

        except Exception as exc:
            logger.exception(
                f"Customer memory distillation failed: {exc}"
            )
            return []

        now = time.time()
        facts: List[MemoryFact] = []

        for fact_data in facts_data:

            text = fact_data.get("text", "")

            if not isinstance(text, str):
                continue

            text = text.strip()

            if not text:
                continue

            tags = _normalise_tags(
                fact_data.get("tags", [])
            )

            # Calculate an initial importance score.
            score = score_memory_fact(
                text=text,
                created_at=now,
                now=now,
                repetition_count=1,
            )

            # Construct the long-term memory object.
            fact = MemoryFact(
                id=str(uuid.uuid4()),
                user_id=customer_id,
                customer_id=customer_id,
                text=text,
                score=score,
                tags=tags,
                created_at=now,
                last_used_at=now,
                ttl_at=None,
                pin=False,
            )

            facts.append(fact)

        if not facts:
            logger.info(
                f"No durable facts found for customer {customer_id}."
            )
            return []

        # Remove duplicate or highly similar facts before storage.
        embedder = getattr(
            self.lt_store,
            "embedder",
            None,
        )

        facts = dedupe_facts(
            facts,
            embedder=embedder,
        )

        try:
            if facts:
                self.lt_store.upsert(facts)

                logger.info(
                    f"Distilled {len(facts)} facts "
                    f"for customer {customer_id}."
                )

        except Exception as exc:
            logger.exception(
                f"Failed to save customer memories: {exc}"
            )
            return []

        # Record the distillation result in Langfuse.
        update_current_observation(
            output=f"Distilled {len(facts)} customer facts",
            usage=usage if usage else None,
            metadata={
                "facts_count": len(facts),
                "customer_id": customer_id,
            },
        )

        return facts

    def _model_name(self) -> str:
        """
        Retrieve the configured LLM model name.

        Different LangChain model integrations expose the model name
        through different attributes.

        Returns:
            Model name, or 'unknown' if it cannot be identified.
        """
        if hasattr(self.llm, "model_name"):
            return self.llm.model_name

        if hasattr(self.llm, "model"):
            return self.llm.model

        return "unknown"


# ===========================================================================
# 2. MEMORY RECALLER — READ PATH
# ===========================================================================


class MemoryRecaller:
    """
    Retrieve relevant short-term and long-term customer memories.

    The recaller provides useful historical context before the AI agent
    generates a response.

    It combines:
        - Short-term memory: recent turns from the current conversation.
        - Long-term memory: semantically relevant durable customer facts.

    A token budget is applied to avoid sending too much historical
    information to the LLM.

    Attributes:
        st_store: ShortTermMemoryStore instance.
        lt_store: LongTermMemoryStore instance.
        tokenizer: Tokenizer used to estimate prompt token consumption.
    """

    def __init__(
        self,
        st_store,
        lt_store,
    ):
        """
        Initialize the memory recaller.

        Args:
            st_store: Store containing recent conversation turns.
            lt_store: Store containing durable customer facts.
        """
        self.st_store = st_store
        self.lt_store = lt_store

        # cl100k_base is commonly used for OpenAI model token estimation.
        self.tokenizer = tiktoken.get_encoding(
            "cl100k_base"
        )

    def count_tokens(self, text: str) -> int:
        """
        Estimate the number of tokens in a text string.

        Args:
            text: Text to tokenize.

        Returns:
            Estimated token count.
        """
        if not text:
            return 0

        return len(
            self.tokenizer.encode(text)
        )

    @observe(name="recall_customer_memory")
    def recall(
        self,
        customer_id: str,
        session_id: str,
        query: str,
        k_st: int = 6,
        k_lt: int = 5,
        max_tokens: int = 500,
    ) -> Tuple[
        List[ConversationTurn],
        List[MemoryFact],
    ]:
        """
        Retrieve relevant memories for the current customer query.

        Workflow:
            1. Retrieve recent turns from the current session.
            2. Search long-term memory using semantic similarity.
            3. Apply a combined token budget.
            4. Return the selected conversation turns and customer facts.
            5. Record retrieval statistics in Langfuse.

        Args:
            customer_id: CRM customer identifier.
            session_id: Current conversation session identifier.
            query: Latest customer message or current agent query.
            k_st: Maximum number of recent turns to retrieve.
            k_lt: Maximum number of long-term facts to retrieve.
            max_tokens: Total estimated token budget for recalled memory.

        Returns:
            Tuple containing:
                - Filtered recent ConversationTurn objects.
                - Filtered relevant MemoryFact objects.

        Important:
            The short-term store is expected to retrieve turns using
            session_id. The conversations table links that session to
            its customer_id.

            The long-term store is expected to support:
                query(customer_id, query_text, k, threshold)
        """
        if not customer_id or not session_id:
            logger.warning(
                "Memory recall requires customer_id and session_id."
            )
            return [], []

        if not query or not query.strip():
            return [], []

        if max_tokens <= 0:
            return [], []

        # ---------------------------------------------------------------
        # Step 1: Retrieve recent conversation turns.
        # ---------------------------------------------------------------
        #
        # The session_id identifies the conversation.
        # The conversations table links it to the authenticated customer.
        #
        # This assumes your ShortTermMemoryStore.recent method accepts
        # session_id and limit, without a duplicated user_id argument.
        #
        st_turns = self.st_store.recent(
            session_id=session_id,
            limit=k_st,
        )

        # ---------------------------------------------------------------
        # Step 2: Retrieve relevant long-term customer facts.
        # ---------------------------------------------------------------
        #
        # Semantic search finds memories that are conceptually related
        # to the customer's current question.
        #
        lt_facts = self.lt_store.query(
            customer_id=customer_id,
            query_text=query,
            k=k_lt,
            threshold=LT_SIM_THRESHOLD,
        )

        # ---------------------------------------------------------------
        # Step 3: Apply the token budget.
        # ---------------------------------------------------------------
        st_filtered, lt_filtered = self._budget_tokens(
            st_turns=st_turns,
            lt_facts=lt_facts,
            max_tokens=max_tokens,
        )

        # Record retrieval information for observability.
        update_current_observation(
            input=query,
            metadata={
                "customer_id": customer_id,
                "session_id": session_id,
                "st_raw": len(st_turns),
                "st_filtered": len(st_filtered),
                "lt_raw": len(lt_facts),
                "lt_filtered": len(lt_filtered),
            },
        )

        logger.info(
            f"Recalled {len(st_filtered)} short-term turns and "
            f"{len(lt_filtered)} long-term facts "
            f"for customer {customer_id}."
        )

        return st_filtered, lt_filtered

    def _budget_tokens(
        self,
        st_turns: List[ConversationTurn],
        lt_facts: List[MemoryFact],
        max_tokens: int,
    ) -> Tuple[
        List[ConversationTurn],
        List[MemoryFact],
    ]:
        """
        Select memories that fit within the configured token budget.

        The default allocation is:
            - 60% for recent conversation turns.
            - 40% for long-term customer facts.

        Recent conversation turns are processed from newest to oldest.
        Long-term facts are processed in the relevance order returned by
        the long-term memory store.

        Args:
            st_turns: Retrieved recent conversation turns.
            lt_facts: Retrieved relevant long-term facts.
            max_tokens: Total token budget.

        Returns:
            Tuple containing the selected short-term turns and
            long-term facts.
        """
        if max_tokens <= 0:
            return [], []

        st_budget = int(max_tokens * 0.6)
        lt_budget = max_tokens - st_budget

        # ----------------------------
        # Short-term memory selection
        # ----------------------------

        st_filtered = []
        st_tokens = 0

        # The latest conversation turns have the highest priority.
        for turn in reversed(st_turns):

            turn_tokens = self.count_tokens(
                turn.content
            )

            if st_tokens + turn_tokens > st_budget:
                continue

            st_filtered.insert(0, turn)
            st_tokens += turn_tokens

            # Keep the recent conversation context concise.
            if len(st_filtered) >= 4:
                break

        # ---------------------------
        # Long-term memory selection
        # ---------------------------

        lt_filtered = []
        lt_tokens = 0

        for fact in lt_facts:

            fact_tokens = self.count_tokens(
                fact.text
            )

            if lt_tokens + fact_tokens > lt_budget:
                continue

            lt_filtered.append(fact)
            lt_tokens += fact_tokens

            if len(lt_filtered) >= 3:
                break

        logger.debug(
            f"Memory token budget: "
            f"ST={st_tokens}/{st_budget}, "
            f"LT={lt_tokens}/{lt_budget}"
        )

        return st_filtered, lt_filtered

    def format_context(
        self,
        st_turns: List[ConversationTurn],
        lt_facts: Optional[List[MemoryFact]] = None,
    ) -> str:
        """
        Convert recalled memories into an LLM-friendly context string.

        The resulting text can be inserted into the LangGraph synthesis
        prompt or another response-generation prompt.

        Args:
            st_turns: Recent conversation turns.
            lt_facts: Relevant long-term customer facts.

        Returns:
            Formatted memory context.

        Important:
            The context is historical information, not verified
            transactional data. The agent must use CRM tools to retrieve
            current order, payment, shipment, and return information.
        """
        lines = []

        # ----------------------------
        # Recent conversation context
        # ----------------------------

        if st_turns:
            lines.append(
                "=== RECENT CONVERSATION ==="
            )

            for turn in st_turns:
                role = turn.role.capitalize()

                lines.append(
                    f"{role}: {turn.content}"
                )

            lines.append("")

        # ---------------------------
        # Long-term customer context
        # ---------------------------

        if lt_facts:
            lines.append(
                "=== LONG-TERM CUSTOMER MEMORY ==="
            )

            for fact in lt_facts:
                tags = ", ".join(
                    getattr(fact, "tags", []) or []
                )

                if tags:
                    lines.append(
                        f"- {fact.text} (Tags: {tags})"
                    )
                else:
                    lines.append(
                        f"- {fact.text}"
                    )

            lines.append("")

        return "\n".join(lines)


# ===========================================================================
# 3. MEMORY FORGET SERVICE — CLEANUP PATH
# ===========================================================================


class MemoryForgetService:
    """
    Manage customer memory deletion and lifecycle cleanup.

    This service provides two operations:

    1. Forget:
       Soft-delete an individual customer fact.

    2. Decay and prune:
       Update memory importance scores and remove expired or low-value
       facts according to the long-term memory store's policies.

    Soft deletion preserves the database record while marking it as
    inactive or deleted, depending on the LongTermMemoryStore schema.

    Attributes:
        lt_store: LongTermMemoryStore instance.
    """

    def __init__(self, lt_store):
        """
        Initialize the memory cleanup service.

        Args:
            lt_store: LongTermMemoryStore instance.
        """
        self.lt_store = lt_store

    def forget(
        self,
        customer_id: str,
        fact_id: str,
    ) -> bool:
        """
        Soft-delete one memory fact belonging to a customer.

        Args:
            customer_id: CRM customer identifier.
            fact_id: UUID of the memory fact to forget.

        Returns:
            True if the store reports that the fact was deleted;
            otherwise False.

        Security:
            The store must scope deletion by both customer_id and fact_id.
            This prevents one customer from deleting another customer's
            memory by supplying an arbitrary fact identifier.
        """
        if not customer_id or not fact_id:
            logger.warning(
                "Cannot forget a fact without customer_id and fact_id."
            )
            return False

        try:
            result = self.lt_store.soft_delete(
                customer_id,
                fact_id,
            )

            logger.info(
                f"Forgot memory fact {fact_id} "
                f"for customer {customer_id}."
            )

            # Support stores that return None after successful deletion.
            return result is not False

        except Exception as exc:
            logger.exception(
                f"Failed to forget memory fact {fact_id}: {exc}"
            )
            return False

    def decay_and_prune(
        self,
        now: Optional[float] = None,
    ) -> int:
        """
        Update memory scores and remove expired or low-value facts.

        The cleanup process is delegated to LongTermMemoryStore.

        Expected store behaviour:
            1. update_scores(now): Recalculate memory importance scores
               using the configured decay policy.
            2. prune(now): Remove or deactivate expired and low-value
               facts according to the store's pruning policy.

        Args:
            now: Optional Unix timestamp. If omitted, the current
                timestamp is used.

        Returns:
            Number of facts pruned, as reported by the store.

        Notes:
            This method is intended for scheduled maintenance, not
            necessarily for every customer message.

            Ensure your LongTermMemoryStore implements the methods
            called here with the indicated keyword arguments.
        """
        if now is None:
            now = time.time()

        try:
            # First update importance scores using the decay policy.
            if hasattr(self.lt_store, "update_scores"):
                self.lt_store.update_scores(
                    now=now
                )

            # Then prune expired or low-value memories.
            if hasattr(self.lt_store, "prune"):
                pruned = self.lt_store.prune(
                    now=now
                )
            else:
                raise AttributeError(
                    "LongTermMemoryStore must implement prune(now=...)."
                )

            pruned = int(pruned or 0)

            logger.info(
                f"Pruned {pruned} customer memory facts "
                f"at timestamp {now}."
            )

            return pruned

        except Exception as exc:
            logger.exception(
                f"Memory decay and pruning failed: {exc}"
            )
            return 0
