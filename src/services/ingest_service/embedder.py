"""
Embedding providers used by the ingestion service.

The module keeps provider dependencies optional and supports OpenAI-compatible,
Sentence Transformers, and a deterministic local fallback implementation.
"""

from __future__ import annotations

import hashlib
import math
import os
from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence


class BaseEmbedder(ABC):
    """Common interface for all embedding implementations."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Return one embedding vector for each text."""

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text])[0]


class OpenAIEmbedder(BaseEmbedder):
    """Generate embeddings with OpenAI or an OpenAI-compatible API."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        dimensions: int | None = None,) -> None:
        
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the 'openai' package to use OpenAI embeddings") from exc

        self.model = model
        self.dimensions = dimensions
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL"),
        )

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []

        kwargs = {"model": self.model, "input": list(texts)}
        if self.dimensions:
            kwargs["dimensions"] = self.dimensions

        response = self.client.embeddings.create(**kwargs)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class SentenceTransformerEmbedder(BaseEmbedder):
    """Generate embeddings locally with a sentence-transformers model."""

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install 'sentence-transformers' to use local embeddings"
            ) from exc

        self.model_name = model
        self.model = SentenceTransformer(model, device=device)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [vector.tolist() if hasattr(vector, "tolist") else list(vector) for vector in vectors]


class HashEmbedder(BaseEmbedder):
    """Deterministic, dependency-free local embeddings for testing/offline use."""

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than zero")
        self.dimensions = dimensions

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors: List[List[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for index in range(self.dimensions):
                digest = hashlib.sha256(f"{index}:{text}".encode("utf-8")).digest()
                value = int.from_bytes(digest[:8], "big") / float(1 << 64)
                vector[index] = (value * 2.0) - 1.0

            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class Embedder(BaseEmbedder):
    """Factory-style embedder selected by provider name or environment variables."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        **kwargs,
    ) -> None:
        provider = (provider or os.getenv("EMBEDDING_PROVIDER", "hash")).lower()

        if provider in {"openai", "azure_openai", "openai-compatible"}:
            self.delegate = OpenAIEmbedder(
                model=model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                dimensions=dimensions,
                **kwargs,
            )
        elif provider in {"sentence-transformers", "sentence_transformer", "huggingface", "local"}:
            self.delegate = SentenceTransformerEmbedder(
                model=model or os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
                **kwargs,
            )
        elif provider in {"hash", "deterministic", "test"}:
            self.delegate = HashEmbedder(dimensions=dimensions or 384)
        else:
            raise ValueError(f"Unknown embedding provider: {provider}")

        self.provider = provider

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        return self.delegate.embed(texts)

    def embed_documents(self, texts: Iterable[str]) -> List[List[float]]:
        return self.embed(list(texts))

    def embed_query(self, text: str) -> List[float]:
        return self.delegate.embed_query(text)


def get_embedder(**kwargs) -> BaseEmbedder:
    """Create the configured embedding implementation."""
    return Embedder(**kwargs)


__all__ = [
    "BaseEmbedder",
    "OpenAIEmbedder",
    "SentenceTransformerEmbedder",
    "HashEmbedder",
    "Embedder",
    "get_embedder",
]
