
"""
Memory policies for the E-commerce Customer Support AI Agent.

Responsibilities:
- Score customer memories.
- Apply memory decay.
- Identify expired or low-value memories.
- Remove semantically duplicated facts.

This module contains memory lifecycle rules.
Database operations are handled by memory stores/repositories.
"""

import math
from typing import List, Optional

import numpy as np
from src.memory.memory_schemas import MemoryFact


# ============================================================
# 1. MEMORY SCORING
# ============================================================

def score_memory_fact(
    text: str,
    created_at: float,
    now: float,
    repetition_count: int = 1,
    explicit_keywords: Optional[List[str]] = None,
) -> float:
    """
    Calculate the importance of a customer memory.

    Score =
        0.5 * recency
        + 0.3 * repetition
        + 0.2 * explicitness

    Example:
        "I prefer cash on delivery for my orders."
    """

    if explicit_keywords is None:
        explicit_keywords = [
            "remember",
            "please remember",
            "always",
            "never",
            "from now on",
            "i prefer",
            "my preferred",
            "i usually",
        ]

    # Recency: newer memories receive higher scores.
    age_days = max(0.0, (now - created_at) / 86400)

    # 30-day half-life.
    recency_score = math.exp(
        -math.log(2) * age_days / 30.0
    )

    # Repetition: repeated preferences receive higher scores.
    repetition_count = max(1, repetition_count)

    repetition_score = min(
        1.0,
        math.log(1 + repetition_count) / math.log(11)
    )

    # Explicitness: identify clearly expressed preferences.
    text_lower = text.lower()

    explicit_matches = sum(
        1 for keyword in explicit_keywords
        if keyword in text_lower
    )

    explicitness_score = min(
        1.0,
        explicit_matches / 2.0
    )

    # Final weighted score.
    score = (
        0.5 * recency_score
        + 0.3 * repetition_score
        + 0.2 * explicitness_score
    )

    return round(min(1.0, max(0.0, score)), 3)


# ============================================================
# 2. MEMORY DECAY
# ============================================================

def apply_decay(
    fact: MemoryFact,
    now: float,
    half_life_days: float = 90.0,
) -> float:
    """
    Reduce a memory's effective score as it becomes older.

    A memory that is frequently accessed stays relevant longer.

    Uses last_used_at rather than created_at.
    """

    if half_life_days <= 0:
        raise ValueError("half_life_days must be greater than zero")

    age_days = max(
        0.0,
        (now - fact.last_used_at) / 86400
    )

    decay_factor = math.exp(
        -math.log(2) * age_days / half_life_days
    )

    return round(fact.score * decay_factor, 3)


# ============================================================
# 3. MEMORY PRUNING
# ============================================================

def should_prune(
    fact: MemoryFact,
    now: float,
    ttl_seconds: int = 90 * 86400,
    min_score: float = 0.1,
    half_life_days: float = 90.0,
) -> bool:
    """
    Determine whether a customer memory should be removed.

    Prune when:
    - Already marked as deleted.
    - Explicit TTL has expired.
    - Default TTL has expired.
    - Decayed score falls below the minimum.

    Pinned memories are protected from automatic pruning.
    """

    # Already soft-deleted.
    if fact.deleted:
        return True

    # Never automatically prune pinned facts.
    if fact.pin:
        return False

    # Check explicitly assigned expiration.
    if fact.ttl_at is not None and now >= fact.ttl_at:
        return True

    # Check default expiration from creation time.
    default_expiry = fact.created_at + ttl_seconds

    if now >= default_expiry:
        return True

    # Check effective score after decay.
    current_score = apply_decay(
        fact=fact,
        now=now,
        half_life_days=half_life_days,
    )

    if current_score < min_score:
        return True

    return False


# ============================================================
# 4. MEMORY DEDUPLICATION
# ============================================================

def dedupe_facts(
    facts: List[MemoryFact],
    similarity_threshold: float = 0.92,
    embedder=None,
) -> List[MemoryFact]:
    """
    Remove semantically duplicated facts within one batch.

    Process:
    1. Generate embeddings for all facts.
    2. Calculate cosine similarities.
    3. Identify highly similar facts.
    4. Keep the highest-scoring fact.

    Facts belonging to different users are never compared.

    The embedder must implement:
        embed_documents(texts) -> List[List[float]]
    """

    if not facts or len(facts) <= 1:
        return facts

    if embedder is None:
        return facts

    try:
        texts = [fact.text for fact in facts]

        raw_embeddings = embedder.embed_documents(texts)

        emb_matrix = np.asarray(
            raw_embeddings,
            dtype=np.float32
        )

        # Validate embedding output.
        if (
            emb_matrix.ndim != 2
            or emb_matrix.shape[0] != len(facts)
            or not np.isfinite(emb_matrix).all()
        ):
            return facts

    except Exception:
        # If embedding generation fails, keep all facts.
        return facts

    # Normalize embeddings.
    norms = np.linalg.norm(
        emb_matrix,
        axis=1,
        keepdims=True
    )

    norms = np.where(norms == 0, 1.0, norms)

    normalized_embeddings = emb_matrix / norms

    # Calculate cosine similarity matrix.
    similarity_matrix = (
        normalized_embeddings @ normalized_embeddings.T
    )

    scores = np.array(
        [fact.score for fact in facts],
        dtype=np.float32
    )

    keep = np.ones(len(facts), dtype=bool)

    # Greedy duplicate removal.
    for i in range(len(facts)):

        if not keep[i]:
            continue

        for j in range(i + 1, len(facts)):

            if not keep[j]:
                continue

            # Never compare different customers.
            if facts[i].user_id != facts[j].user_id:
                continue

            similarity = similarity_matrix[i, j]

            if similarity < similarity_threshold:
                continue

            # Pinned facts take priority.
            if facts[i].pin and not facts[j].pin:
                keep[j] = False

            elif facts[j].pin and not facts[i].pin:
                keep[i] = False
                break

            # Otherwise retain the higher-scoring fact.
            elif scores[i] >= scores[j]:
                keep[j] = False

            else:
                keep[i] = False
                break

    return [
        fact
        for fact, should_keep in zip(facts, keep)
        if should_keep
    ]
