"""
Text chunking strategies for the ingestion pipeline.

The module has no required third-party dependencies.  It provides small,
predictable functions that can be used independently or through
chunk_text.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple


_SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_WORD_PATTERN = re.compile(r"[A-Za-z0-Z0-9]+(?:'[A-Za-z0-Z0-9]+)?")


def _normalise_text(text: str) -> str:
    """Return text with line whitespace normalised but otherwise unchanged.

    Args:
        text: Input text to normalise.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return re.sub(r"[ \t]+", " ", text).strip()


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences without losing punctuation or paragraph breaks.

    Args:
        text: Text to split into sentences.
    """
    parts = _SENTENCE_PATTERN.split(text)
    return [part.strip() for part in parts if part.strip()]


def _split_words(text: str) -> List[str]:
    """Return lowercase words longer than one character.

    Args:
        text: Text from which to extract words.
    """
    return [word.lower() for word in _WORD_PATTERN.findall(text) if len(word) > 1]


def fixed_chunk(text: str, chunk_size: int = 1000) -> List[str]:
    """Split text into consecutive chunks of at most chunk_size characters.

    This is the fastest and most predictable strategy.  Chunks do not overlap,
    and the final chunk contains the remainder when it is shorter than the size.

    Args:
        text: Text to split into chunks.
        chunk_size: Maximum number of characters per chunk.
    """
    text = _normalise_text(text)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if not text:
        return []

    return [text[index:index + chunk_size]
            for index in range(0, len(text), chunk_size)]


def sliding_chunk(text: str, 
                  chunk_size: int = 1000,
                  overlap: int = 200) -> List[str]:
    """Split text into overlapping character chunks.

    overlap must be smaller than chunk_size.  Repeating a small amount
    of text at each boundary helps retrieval systems avoid missing information
    that starts near the boundary between two chunks.

    Args:
        text: Text to split into overlapping chunks.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters shared between adjacent chunks.
    """
    text = _normalise_text(text)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if not text:
        return []

    chunks: List[str] = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def _cosine_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    """Calculate cosine similarity from the token frequencies of two texts.

    Args:
        left: Tokens from the first text.
        right: Tokens from the second text.
    """
    left_counts = Counter(left)
    right_counts = Counter(right)
    shared = set(left_counts) & set(right_counts)
    dot_product = sum(left_counts[word] * right_counts[word] for word in shared)
    left_length = math.sqrt(sum(value * value for value in left_counts.values()))
    right_length = math.sqrt(sum(value * value for value in right_counts.values()))
    if left_length == 0 or right_length == 0:
        return 0.0
    return dot_product / (left_length * right_length)


def semantic_chunk(text: str, 
                   max_chunk_size: int = 1000,
                   similarity_threshold: float = 0.25) -> List[str]:
    """
    Group sentences that are semantically similar and related in topic.

    Sentences are grouped by cosine similarity of their word frequencies.
    A new chunk starts when similarity drops below similarity_threshold or
    the maximum character size would be exceeded.  This works offline; it does
    not require an embedding model or vector service.

    Args:
        text: Text to split into semantically related chunks.
        max_chunk_size: Maximum number of characters per chunk.
        similarity_threshold: Minimum cosine similarity for grouping sentences.
    """
    text = _normalise_text(text)
    if max_chunk_size <= 0:
        raise ValueError("max_chunk_size must be greater than zero")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0 and 1")
    if not text:
        return []

    sentences = _split_sentences(text)
    chunks: List[str] = []
    current: List[str] = []

    for sentence in sentences:
        candidate = " ".join(current + [sentence])

        if current:
            previous_words = _split_words(current[-1])
            sentence_words = _split_words(sentence)
            is_dissimilar = (_cosine_similarity(previous_words, sentence_words)
                             < similarity_threshold)
        else:
            is_dissimilar = False

        exceeds_size = len(candidate) > max_chunk_size
        if (is_dissimilar or exceeds_size) and current:
            chunks.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)

    if current:
        chunks.append(" ".join(current))

    return chunks


def parent_child_chunk(text: str, 
                       parent_size: int = 2000,
                       child_size: int = 500,
                       child_overlap: int = 50) -> List[dict]:
    """Create parent chunks and smaller child chunks for hierarchical retrieval.

    Each returned item has the shape {"parent": parent, "children": [...]}.
    Parents provide context during generation, while children provide precise
    text for retrieval.

    Args:
        text: Text to split into parent and child chunks.
        parent_size: Maximum number of characters per parent chunk.
        child_size: Maximum number of characters per child chunk.
        child_overlap: Number of characters shared between adjacent children.
    """
    text = _normalise_text(text)
    if parent_size <= 0:
        raise ValueError("parent_size must be greater than zero")
    if child_size <= 0:
        raise ValueError("child_size must be greater than zero")
    if child_overlap < 0:
        raise ValueError("child_overlap cannot be negative")
    if child_overlap >= child_size:
        raise ValueError("child_overlap must be smaller than child_size")
    if not text:
        return []

    result: List[dict] = []
    for parent in fixed_chunk(text, parent_size):
        children = sliding_chunk(parent, child_size, child_overlap)
        result.append({"parent": parent, "children": children})
    return result


def query_focused_chunk(text: str, 
                        query: str, 
                        chunk_size: int = 1000,
                        chunk_overlap: int = 100,
                        top_k: Optional[int] = None) -> List[str]:
    """
    Rank overlapping text chunks by relevance to a query.

    Chunk relevance is calculated with cosine similarity over word-frequency
    vectors.  The original text order is not preserved in the result; chunks
    are returned with the highest-scoring chunks first.  Use top_k to limit
    the number returned.

    Args:
        text: Text to split into candidate chunks.
        query: Query used to rank candidate chunks.
        chunk_size: Maximum number of characters per candidate chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.
        top_k: Maximum number of highest-scoring chunks to return, or None
            to return all candidates.
    """
    text = _normalise_text(text)
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not text:
        return []

    query_words = _split_words(query)
    candidates = sliding_chunk(text, chunk_size, chunk_overlap)

    ranked: List[Tuple[float, int, str]] = []
    for index, chunk in enumerate(candidates):
        score = _cosine_similarity(query_words, _split_words(chunk))
        ranked.append((score, index, chunk))

    # Sorting by score first and source position second gives stable ordering.
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked if top_k is None else ranked[:top_k]
    return [chunk for _, _, chunk in selected]


def chunk_text(text: str, strategy: str = "fixed", **options) -> object:
    """
    Dispatch to a chunking strategy by name.

    Supported names are semantic, fixed, sliding, parent-child, and
    query-focused.  Extra keyword arguments are passed to the chosen
    strategy function.

    Args:
        text: Text to pass to the selected chunking strategy.
        strategy: Name of the chunking strategy to use.
        **options: Keyword arguments forwarded to the selected strategy.
    """
    if not isinstance(strategy, str):
        raise TypeError("strategy must be a string")

    normalised = strategy.strip().lower().replace("_", "-")
    strategies = {
        "fixed": fixed_chunk,
        "sliding": sliding_chunk,
        "semantic": semantic_chunk,
        "parent-child": parent_child_chunk,
        "query-focused": query_focused_chunk,
    }

    if normalised not in strategies:
        supported = ", ".join(sorted(strategies))
        raise ValueError("Unknown chunking strategy. Supported: " + supported)
    return strategies[normalised](text, **options)
