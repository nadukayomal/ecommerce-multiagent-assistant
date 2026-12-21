"""Unit tests for the memory dataclasses and short-term memory store."""

from types import SimpleNamespace

from src.memory.memory_schemas import (
    Conversation,
    ConversationTurn,
    Episode,
    MemoryFact,
    Procedure,
)


def test_conversation_round_trip_fields():
    conversation = Conversation(
        user_id="customer-1",
        session_id="session-1",
        channel="WEB",
        status="ACTIVE",
        started_at=100.0,
        metadata={"source": "test"},
    )

    assert conversation.user_id == "customer-1"
    assert conversation.session_id == "session-1"
    assert conversation.channel == "WEB"
    assert conversation.status == "ACTIVE"
    assert conversation.metadata["source"] == "test"


def test_conversation_turn_round_trip():
    turn = ConversationTurn(
        id="turn-1",
        user_id="customer-1",
        session_id="session-1",
        role="user",
        content="I prefer cash on delivery.",
        created_at=100.0,
    )

    restored = ConversationTurn.from_dict(turn.to_dict())

    assert restored == turn
    assert restored.role == "user"
    assert restored.content == "I prefer cash on delivery."


def test_memory_fact_round_trip():
    fact = MemoryFact(
        id="fact-1",
        user_id="customer-1",
        text="Customer prefers email updates.",
        score=0.8,
        tags=["preference", "communication"],
        created_at=100.0,
        last_used_at=200.0,
    )

    restored = MemoryFact.from_dict(fact.to_dict())

    assert restored == fact
    assert restored.tags == ["preference", "communication"]
    assert restored.deleted is False


def test_memory_fact_supports_customer_id_store_contract():
    fact = MemoryFact(
        id="fact-2",
        user_id="customer-2",
        customer_id="customer-2",
        text="Customer prefers email updates.",
        score=0.8,
    )

    restored = MemoryFact.from_dict(fact.to_dict())

    assert fact.customer_id == fact.user_id
    assert restored.customer_id == "customer-2"


def test_episode_round_trip_with_conversation_turn():
    turn = ConversationTurn(
        user_id="customer-1",
        session_id="session-1",
        role="assistant",
        content="I will check the order.",
        created_at=200.0,
    )
    episode = Episode(
        id="episode-1",
        user_id="customer-1",
        session_id="session-1",
        summary="Customer asked for an order status update.",
        topic_tags=["orders", "shipping"],
        start_at=100.0,
        end_at=200.0,
        turn_count=1,
        turns=[turn],
    )

    restored = Episode.from_dict(episode.to_dict())

    assert restored == episode
    assert restored.customer_id == "customer-1"
    assert restored.turns[0].content == "I will check the order."


def test_procedure_round_trip():
    procedure = Procedure(
        id="procedure-1",
        name="process_return_request",
        description="Guide a customer through a return request.",
        steps=[
            {"action": "Verify the order"},
            {"action": "Check return eligibility"},
        ],
        context_when="Customer wants to return a product.",
        conditions={"return_window_days": 30},
        examples=["I want to return this order"],
        category="returns",
        active=True,
    )

    restored = Procedure.from_dict(procedure.to_dict())

    assert restored == procedure
    assert restored.format_steps().startswith("**process_return_request**")


class FakeSession:
    """Minimal session used to test the short-term store without Supabase."""

    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.closed = False
        self.execute_calls = []

    def execute(self, statement, parameters=None):
        self.execute_calls.append((statement, parameters))
        if "SELECT role" in str(statement):
            return SimpleNamespace(
                fetchall=lambda: [
                    SimpleNamespace(
                        role="assistant",
                        content="The order is processing.",
                        created_at=SimpleNamespace(
                            timestamp=lambda: 200.0
                        ),
                    )
                ]
            )
        return SimpleNamespace()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1

    def close(self):
        self.closed = True


def test_short_term_store_add_recent_and_clear():
    from src.memory.short_term_store import ShortTermMemoryStore

    session = FakeSession()
    store = ShortTermMemoryStore(
        supabase_session_factory=lambda: session,
        max_turns=10,
        ttl_seconds=3600,
    )
    turn = ConversationTurn(
        user_id="",
        session_id="",
        role="user",
        content="What is the status of my order?",
        created_at=0.0,
    )

    store.add("customer-1", "session-1", turn)
    assert session.commits == 1
    assert turn.user_id == "customer-1"
    assert turn.session_id == "session-1"
    assert turn.created_at > 0

    recent = store.recent("customer-1", "session-1", k=5)
    assert len(recent) == 1
    assert recent[0].role == "assistant"
    assert recent[0].content == "The order is processing."

    store.clear("customer-1", "session-1")
    assert session.commits == 2
