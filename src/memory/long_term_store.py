
"""
Long-term memory store for the E-commerce Customer Support Agent.

Backend:
    Supabase PostgreSQL + pgvector

Responsibilities:
    1. Store customer memory facts.
    2. Generate embeddings.
    3. Perform semantic deduplication.
    4. Retrieve relevant customer memories.
    5. Manage memory expiration.
    6. Apply temporal decay.
    7. Soft-delete unnecessary memories.
"""

from loguru import logger
from datetime import datetime, timezone
from typing import Iterable, List

from sqlalchemy import select, update, and_, text

from src.memory.memory_schemas import MemoryFact
from src.memory.memory_policy import apply_decay, should_prune

from src.infrastructure.db.sql_client import (
    mem_facts_table,
    get_session
)


def _to_datetime(timestamp: float | None) -> datetime | None:
    """Convert Unix timestamp to timezone-aware datetime."""

    if timestamp is None:
        return None

    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


class LongTermMemoryStore:
    """
    Customer-specific long-term memory store.

    Stores persistent customer facts and preferences.

    Each memory belongs to a specific customer.
    Semantic retrieval is restricted to that customer.
    """

    DEDUP_SIMILARITY = 0.92

    def __init__(self, embedder):
        """
        Initialize the memory store.

        Args:
            embedder:
                Embedding model used to generate
                document and query embeddings.
        """
        self.embedder = embedder

    # -------------------------------------------------
    # 1. INSERT OR UPDATE CUSTOMER MEMORIES
    # -------------------------------------------------

    def upsert(self, facts: Iterable[MemoryFact]) -> None:
        """
        Insert new memories or merge similar existing memories.

        Prevents duplicate customer preferences and facts.
        """

        facts_list = list(facts)

        if not facts_list:
            return

        session = get_session()

        try:
            # Generate embeddings for incoming memories.
            texts = [fact.text for fact in facts_list]

            embeddings = self.embedder.embed_documents(texts)

            inserted = 0
            merged = 0

            for fact, embedding in zip(facts_list, embeddings):

                embedding_str = str(embedding)

                # Search for a similar memory belonging
                # to the SAME customer.
                existing = session.execute(
                    text("""
                        SELECT
                            id::text,
                            score,
                            1 - (
                                embedding <=> CAST(:emb AS vector)
                            ) AS sim

                        FROM mem_facts

                        WHERE customer_id = :customer_id
                          AND deleted = FALSE

                          AND (
                              ttl_at IS NULL
                              OR ttl_at > NOW()
                          )

                          AND 1 - (
                              embedding <=> CAST(:emb AS vector)
                          ) >= :threshold

                        ORDER BY embedding <=> CAST(:emb AS vector)

                        LIMIT 1
                    """),
                    {
                        "emb": embedding_str,
                        "customer_id": fact.customer_id,
                        "threshold": self.DEDUP_SIMILARITY
                    }
                ).first()

                if existing:

                    # Merge into existing memory.
                    new_score = max(
                        existing.score,
                        fact.score
                    )

                    session.execute(
                        update(mem_facts_table)
                        .where(
                            mem_facts_table.c.id == existing.id
                        )
                        .values(
                            score=new_score,
                            last_used_at=datetime.now(timezone.utc)
                        )
                    )

                    merged += 1

                    logger.info(
                        "Merged customer memory {} (similarity={:.3f})",
                        existing.id,
                        existing.sim
                    )

                else:

                    # Insert new customer memory.
                    session.execute(
                        mem_facts_table.insert().values(
                            id=fact.id,
                            customer_id=fact.customer_id,
                            text=fact.text,
                            embedding=embedding,
                            score=fact.score,
                            tags=fact.tags,
                            created_at=_to_datetime(fact.created_at),
                            last_used_at=_to_datetime(fact.last_used_at),
                            ttl_at=_to_datetime(fact.ttl_at),
                            pin=fact.pin,
                            deleted=False
                        )
                    )

                    inserted += 1

            session.commit()

            logger.info(
                "Customer {} memory upsert completed: "
                "{} inserted, {} merged",
                facts_list[0].customer_id,
                inserted,
                merged
            )

        except Exception as e:

            session.rollback()

            logger.exception(
                "Failed to store customer memories: {}",
                e
            )

            raise

        finally:
            session.close()

    # -------------------------------------------------
    # 2. SEMANTIC CUSTOMER MEMORY RETRIEVAL
    # -------------------------------------------------

    def query(
                self,
                customer_id: str,
                query_text: str,
                k: int = 4,
                threshold: float = 0.75
                ) -> List[MemoryFact]:
        """
        Retrieve relevant customer memories using
        semantic similarity.

        Only retrieves memories belonging to customer_id.
        """

        query_embedding = self.embedder.embed_query(query_text)

        session = get_session()

        try:

            embedding_str = str(query_embedding)

            query_sql = text("""
                SELECT
                    id::text AS id,
                    customer_id,
                    text,
                    score,
                    tags,
                    created_at,
                    last_used_at,
                    ttl_at,
                    pin,

                    1 - (
                        embedding <=> CAST(:embedding AS vector)
                    ) AS similarity

                FROM mem_facts

                WHERE customer_id = :customer_id

                    AND deleted = FALSE

                    AND (
                        ttl_at IS NULL
                        OR ttl_at > NOW()
                    )

                    AND 1 - (
                        embedding <=> CAST(:embedding AS vector)
                    ) >= :threshold

                ORDER BY embedding <=> CAST(:embedding AS vector)

                LIMIT :k
            """)

            # Configure probes for an IVFFlat index.
            session.execute(
                text("SET LOCAL ivfflat.probes = 10")
            )

            results = session.execute(
                query_sql,
                {
                    "embedding": embedding_str,
                    "customer_id": customer_id,
                    "threshold": threshold,
                    "k": k
                }
            ).fetchall()

            facts = []

            for row in results:

                fact = MemoryFact(
                    id=row.id,
                    user_id=row.customer_id,
                    customer_id=row.customer_id,
                    text=row.text,
                    score=row.score,
                    tags=row.tags or [],

                    created_at=(
                        row.created_at.timestamp()
                        if row.created_at else 0.0
                    ),

                    last_used_at=(
                        row.last_used_at.timestamp()
                        if row.last_used_at else 0.0
                    ),

                    ttl_at=(
                        row.ttl_at.timestamp()
                        if row.ttl_at else None
                    ),

                    pin=row.pin
                )

                facts.append(fact)

            # Update last access time for retrieved memories.
            if facts:
                session.execute(
                    update(mem_facts_table)
                    .where(
                        and_(
                            mem_facts_table.c.id.in_(
                                [fact.id for fact in facts]
                            ),
                            mem_facts_table.c.customer_id == customer_id
                        )
                    )
                    .values(
                        last_used_at=datetime.now(timezone.utc)
                    )
                )

                session.commit()

            logger.info(
                "Retrieved {} memories for customer {}",
                len(facts),
                customer_id
            )

            return facts

        except Exception as e:

            session.rollback()

            logger.exception(
                "Customer memory retrieval failed: {}",
                e
            )

            raise

        finally:
            session.close()

    # -------------------------------------------------
    # 3. GET ALL CUSTOMER MEMORIES
    # -------------------------------------------------

    def get_all_facts(
        self,
        customer_id: str
    ) -> List[MemoryFact]:
        """
        Retrieve all non-deleted memories for a customer.
        """

        session = get_session()

        try:

            results = session.execute(
                select(mem_facts_table).where(
                    and_(
                        mem_facts_table.c.customer_id == customer_id,
                        mem_facts_table.c.deleted == False
                    )
                )
            ).fetchall()

            facts = []

            for row in results:

                facts.append(
                    MemoryFact(
                        id=str(row.id),
                        user_id=row.customer_id,
                        customer_id=row.customer_id,
                        text=row.text,
                        score=row.score,
                        tags=row.tags or [],

                        created_at=(
                            row.created_at.timestamp()
                            if row.created_at else 0.0
                        ),

                        last_used_at=(
                            row.last_used_at.timestamp()
                            if row.last_used_at else 0.0
                        ),

                        ttl_at=(
                            row.ttl_at.timestamp()
                            if row.ttl_at else None
                        ),

                        pin=row.pin
                    )
                )

            return facts

        finally:
            session.close()

    # -------------------------------------------------
    # 4. SOFT DELETE CUSTOMER MEMORY
    # -------------------------------------------------

    def soft_delete(
        self,
        customer_id: str,
        fact_id: str
    ) -> None:
        """
        Soft-delete a memory belonging to a customer.

        Both IDs are required to prevent cross-customer
        memory modification.
        """

        session = get_session()

        try:

            session.execute(
                update(mem_facts_table)
                .where(
                    and_(
                        mem_facts_table.c.id == fact_id,
                        mem_facts_table.c.customer_id == customer_id
                    )
                )
                .values(deleted=True)
            )

            session.commit()

            logger.info(
                "Deleted memory {} for customer {}",
                fact_id,
                customer_id
            )

        except Exception as e:

            session.rollback()

            logger.exception(
                "Failed to delete customer memory: {}",
                e
            )

            raise

        finally:
            session.close()

    # -------------------------------------------------
    # 5. PRUNE UNNECESSARY MEMORIES
    # -------------------------------------------------

    def prune(self, customer_id: str) -> int:
        """
        Remove expired or low-value customer memories.
        """

        facts = self.get_all_facts(customer_id)

        pruned_count = 0

        for fact in facts:

            # Pinned memories are protected.
            if fact.pin:
                continue

            if should_prune(fact):

                self.soft_delete(
                    customer_id=customer_id,
                    fact_id=fact.id
                )

                pruned_count += 1

        logger.info(
            "Pruned {} memories for customer {}",
            pruned_count,
            customer_id
        )

        return pruned_count

    # -------------------------------------------------
    # 6. APPLY TEMPORAL DECAY
    # -------------------------------------------------

    def update_scores(self, customer_id: str) -> None:
        """
        Apply temporal decay to customer memory scores.
        """

        facts = self.get_all_facts(customer_id)

        session = get_session()

        try:

            updated = 0

            for fact in facts:

                # Pinned memories are protected from decay.
                if fact.pin:
                    continue

                new_score = apply_decay(fact)

                session.execute(
                    update(mem_facts_table)
                    .where(
                        and_(
                            mem_facts_table.c.id == fact.id,
                            mem_facts_table.c.customer_id == customer_id
                        )
                    )
                    .values(score=new_score)
                )

                updated += 1

            session.commit()

            logger.info(
                "Updated {} memory scores for customer {}",
                updated,
                customer_id
            )

        except Exception as e:

            session.rollback()

            logger.exception(
                "Failed to update memory scores: {}",
                e
            )

            raise

        finally:
            session.close()