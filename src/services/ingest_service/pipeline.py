"""Load configured knowledge sources, chunk them, embed them, and index them."""

from __future__ import annotations

from collections.abc import Mapping
import html
from pathlib import Path
import re
from typing import Any
from loguru import logger

from src.services.ingest_service.chunkers import chunk_text
from src.services.ingest_service.embedder import get_embedder
from src.utils.config_utils import get_rag_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """
    Validate and return a named mapping from the RAG configuration.

    Args:
        parent: Configuration mapping containing the requested section.
        key: Name of the section to retrieve.

    Returns:
        The requested section as a mapping.
    """
    value = parent.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"RAG configuration section {key!r} must be a mapping")
    return value


def _configured_paths(data_config: Mapping[str, Any], project_root: Path) -> list[Path]:
    """
    Find unique source files under the configured data paths.

    Args:
        data_config: Data paths and allowed file extensions from rag.yaml.
        project_root: Root used to resolve relative paths.

    Returns:
        Supported source file paths in deterministic order.
    """
    configured_paths = [
        data_config.get(key)
        for key in ("path", "faq", "policies", "guides")
        if data_config.get(key)
    ]
    if not configured_paths:
        raise ValueError("RAG configuration must define at least one data path")

    extensions = data_config.get("file_types", [".md", ".txt", ".pdf"])
    if not isinstance(extensions, list) or not all(
        isinstance(extension, str) for extension in extensions
    ):
        raise ValueError("RAG data file_types must be a list of extensions")
    allowed_extensions = {
        extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        for extension in extensions
    }

    files: dict[str, Path] = {}
    for configured_path in configured_paths:
        if not isinstance(configured_path, str):
            raise ValueError("Configured RAG data paths must be strings")
        path = Path(configured_path)
        if not path.is_absolute():
            path = project_root / path
        path = path.resolve()
        if not path.exists():
            logger.warning("Configured RAG data path does not exist: {}", path)
            continue

        candidates = [path] if path.is_file() else path.rglob("*")
        for candidate in candidates:
            if candidate.is_file() and candidate.suffix.lower() in allowed_extensions:
                files[str(candidate.resolve()).casefold()] = candidate.resolve()

    if not files:
        raise FileNotFoundError("No supported files found in the configured RAG data paths")
    return sorted(files.values(), key=lambda item: str(item).casefold())


def _source_name(path: Path, project_root: Path) -> str:
    """
    Represent a source path relative to the project when possible.

    Args:
        path: Absolute path to a source file.
        project_root: Project root used for making paths relative.

    Returns:
        A portable project-relative path, or the absolute path when external.
    """
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _clean_markdown(text: str) -> str:
    """Remove Markdown formatting while preserving its readable content.

    Args:
        text: Markdown source text to clean before chunking.

    Returns:
        Plain text with heading, list, link, code, and table markers removed.
    """
    cleaned_lines = []
    for line in text.splitlines():
        if re.match(r"^\s{0,3}(?:`{3,}|~{3,})", line):
            continue
        if re.fullmatch(r"\s{0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})", line):
            continue
        if re.fullmatch(
            r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", line
        ):
            continue
        if re.match(r"^\s{0,3}\[[^\]]+\]:\s+\S+", line):
            continue

        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
        line = re.sub(r"^\s{0,3}>\s?", "", line)
        line = re.sub(r"^\s{0,3}(?:[-+*]|\d+[.)])\s+", "", line)
        line = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", line)
        line = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", line)
        line = re.sub(r"(?<!\w)(?:`+|\*{1,2}|_{1,2}|~{2})(?=\S)", "", line)
        line = re.sub(r"(?<=\S)(?:`+|\*{1,2}|_{1,2}|~{2})(?!\w)", "", line)
        line = re.sub(r"<(/?)[A-Za-z][^>]*>", "", line)
        line = html.unescape(line).replace("|", " ")
        cleaned_lines.append(line)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def _read_source(path: Path, project_root: Path) -> list[dict[str, Any]]:
    """Read a text source or extract non-empty pages from a PDF.

    Args:
        path: Source file to read.
        project_root: Project root used to create source metadata.

    Returns:
        Text records containing content, source, title, and optional page number.
    """
    source = _source_name(path, project_root)
    if path.suffix.lower() != ".pdf":
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".md":
            text = _clean_markdown(text)
        return [{"text": text, "source": source, "title": path.stem}]

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "PDF sources are configured; install the pypdf package to ingest them"
        ) from exc

    documents = []
    for page_number, page in enumerate(PdfReader(str(path)).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(
                {
                    "text": text,
                    "source": source,
                    "title": path.stem,
                    "page_number": page_number,
                }
            )
    return documents


def _make_chunks(
                document: Mapping[str, Any],
                strategy: str,
                chunk_options: Mapping[str, Any],
                chunk_index_start: int,
                include_source_metadata: bool,
                include_page_number: bool,
                ) -> list[dict[str, Any]]:
    """
    Convert a document into indexed chunk records with source metadata.

    Args:
        document: Source text and its metadata.
        strategy: Chunking strategy selected in rag.yaml.
        chunk_options: Strategy-specific options passed to the chunker.
        chunk_index_start: Index assigned to the first generated chunk.
        include_source_metadata: Whether to attach source and title fields.
        include_page_number: Whether to attach a PDF page number when present.

    Returns:
        Chunk records ready for embedding and vector-store upsert.
    """
    result = chunk_text(str(document["text"]), strategy=strategy, **chunk_options)
    if not isinstance(result, list):
        raise TypeError(f"Chunker {strategy!r} must return a list")

    chunks: list[dict[str, Any]] = []
    if strategy.strip().lower().replace("_", "-") == "parent-child":
        for parent_index, parent in enumerate(result):
            if not isinstance(parent, Mapping):
                raise TypeError("Parent-child chunker returned an invalid parent record")
            parent_text = parent.get("parent")
            children = parent.get("children")
            if not isinstance(parent_text, str) or not isinstance(children, list):
                raise TypeError("Parent-child chunker returned an invalid parent record")

            parent_id = (
                f"{document['source']}:{document.get('page_number', 0)}:{parent_index}"
            )
            for child_index, child_text in enumerate(children):
                if not isinstance(child_text, str):
                    raise TypeError("Parent-child chunker returned a non-string child")
                chunk: dict[str, Any] = {
                    "text": child_text,
                    "strategy": strategy,
                    "chunk_index": chunk_index_start + len(chunks),
                    "parent_text": parent_text,
                    "parent_id": parent_id,
                    "parent_index": parent_index,
                    "child_index": child_index,
                }
                chunks.append(chunk)
    else:
        for text in result:
            if not isinstance(text, str):
                raise TypeError(f"Chunker {strategy!r} returned a non-string chunk")
            chunks.append(
                {
                    "text": text,
                    "strategy": strategy,
                    "chunk_index": chunk_index_start + len(chunks),
                }
            )

    for chunk in chunks:
        if include_source_metadata:
            chunk["url"] = document["source"]
            chunk["source"] = document["source"]
            chunk["title"] = document["title"]
        if include_page_number and "page_number" in document:
            chunk["page_number"] = document["page_number"]
    return chunks


def run_ingest(config: Mapping[str, Any] | None = None) -> int:
    """
    Ingest configured source files into the configured Qdrant collection.

    The function reads data, chunking, embedding, retrieval-metric, vector-store,
    and indexing settings from rag.yaml, then embeds and upserts the resulting
    records in batches.

    Args:
        config: Optional RAG configuration mapping. The project YAML is loaded
            when omitted.

    Returns:
        Number of child or regular chunks written to Qdrant.
    """
    configuration = get_rag_config() if config is None else config
    if not isinstance(configuration, Mapping):
        raise ValueError("RAG configuration must be a mapping")

    data_config = _mapping(configuration, "data")
    rag_config = _mapping(configuration, "rag")
    chunking_config = _mapping(rag_config, "chunking")
    embedding_config = _mapping(rag_config, "embedding")
    retrieval_config = _mapping(rag_config, "retrieval")
    vector_store_config = _mapping(rag_config, "vector_store")
    indexing_config = rag_config.get("indexing", {})

    if not isinstance(indexing_config, Mapping):
        raise ValueError("RAG configuration section 'indexing' must be a mapping")

    strategy = chunking_config.get("strategy")
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError("RAG chunking strategy must be a non-empty string")
    if strategy.strip().lower().replace("_", "-") == "query-focused":
        raise ValueError("query-focused chunking requires a query and cannot index sources")
    
    chunk_options = {
        key: value for key, value in chunking_config.items() if key != "strategy"
    }

    source_files = _configured_paths(data_config, PROJECT_ROOT)
    chunks: list[dict[str, Any]] = []
    chunk_counts: dict[str, int] = {}

    for source_file in source_files:
        documents = _read_source(source_file, PROJECT_ROOT)
        for document in documents:
            source = document["source"]
            source_index = chunk_counts.get(source, 0)
            document_chunks = _make_chunks(
                document=document,
                strategy=strategy,
                chunk_options=chunk_options,
                chunk_index_start=source_index,
                include_source_metadata=bool(
                    indexing_config.get("include_source_metadata", True)
                ),
                include_page_number=bool(indexing_config.get("include_page_number", True)),
            )
            chunks.extend(document_chunks)
            chunk_counts[source] = source_index + len(document_chunks)

    if not chunks:
        raise ValueError("No text chunks were produced from the configured RAG sources")

    provider = embedding_config.get("provider")

    if not isinstance(provider, str) or not provider:
        raise ValueError("RAG embedding provider must be configured")
    
    embedder_options = {
        "provider": provider,
        "model": embedding_config.get("model"),
        "dimensions": embedding_config.get("dimensions"),
    }

    if embedding_config.get("device") is not None:
        embedder_options["device"] = embedding_config["device"]

    embedder = get_embedder(**embedder_options)
    batch_size = embedding_config.get("batch_size", 64)

    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("RAG embedding batch_size must be a positive integer")

    vector_store_provider = vector_store_config.get("provider", "qdrant")

    if vector_store_provider != "qdrant":
        raise ValueError(f"Unsupported RAG vector store provider: {vector_store_provider}")
    
    collection_name = vector_store_config.get("collection_name")

    if not isinstance(collection_name, str) or not collection_name:
        raise ValueError("RAG vector_store collection_name must be configured")

    from qdrant_client.http.models import Distance

    metric = retrieval_config.get("vector_metric", "cosine")

    if not isinstance(metric, str):
        raise ValueError("RAG retrieval vector_metric must be a string")
    
    try:
        distance = Distance[metric.upper()]
    except KeyError as exc:
        raise ValueError(f"Unsupported Qdrant vector metric: {metric}") from exc

    from src.infrastructure.db.qdrant_client import ensure_collection, upsert_chunks

    collection_ready = False
    total = 0

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed([chunk["text"] for chunk in batch])
        if len(vectors) != len(batch):
            raise ValueError("Embedding provider returned a different number of vectors")
        if not vectors or not vectors[0]:
            raise ValueError("Embedding provider returned an empty vector")
        vector_size = len(vectors[0])
        if any(len(vector) != vector_size for vector in vectors):
            raise ValueError("Embedding provider returned vectors with inconsistent dimensions")

        if not collection_ready:
            ensure_collection(
                collection_name=collection_name,
                vector_size=vector_size,
                distance=distance,
            )
            collection_ready = True
        total += upsert_chunks(
            chunks=batch,
            embeddings=vectors,
            collection_name=collection_name,
            batch_size=batch_size,
        )

    logger.info(
        "Indexed {} chunks from {} source files into '{}'",
        total,
        len(source_files),
        collection_name,
    )
    return total


__all__ = ["run_ingest"]