from pathlib import Path

from src.infrastructure.db import qdrant_client
from src.services.ingest_service import pipeline
from src.services.chat_service import rag_service
from src.services.ingest_service.embedder import HashEmbedder
from scripts import ingest_to_qdrant


def test_clean_markdown_removes_formatting_and_keeps_content():
    cleaned = pipeline._clean_markdown(
        "# **Warranty**\n"
        "- Read `terms_of_service` and *return policy*.\n"
        "[Read the guide](https://example.com/guide)\n"
        "> Keep this note.\n"
        "| Section | Value |\n"
        "| --- | --- |\n"
        "| Refund | **available** |"
    )

    assert "Warranty" in cleaned
    assert "terms_of_service" in cleaned
    assert "return policy" in cleaned
    assert "Read the guide" in cleaned
    assert "Keep this note." in cleaned
    assert "Refund" in cleaned and "available" in cleaned
    assert not any(marker in cleaned for marker in ("#", "*", "`", "[", "|"))


def test_run_ingest_reads_yaml_settings_and_indexes_parent_child_chunks(
    tmp_path, monkeypatch
):
    source_directory = tmp_path / "data" / "faq"
    source_directory.mkdir(parents=True)
    (source_directory / "faq.md").write_text(
        "Customer support text for a parent and child chunk test.", encoding="utf-8"
    )
    monkeypatch.setattr(pipeline, "PROJECT_ROOT", Path(tmp_path))

    configuration = {
        "data": {
            "path": "data",
            "faq": "data/faq",
            "file_types": [".md"],
        },
        "rag": {
            "chunking": {
                "strategy": "parent-child",
                "parent_size": 30,
                "child_size": 12,
                "child_overlap": 2,
            },
            "embedding": {
                "provider": "hash",
                "model": "test-model",
                "dimensions": 2,
                "batch_size": 2,
            },
            "retrieval": {"vector_metric": "cosine"},
            "vector_store": {
                "provider": "qdrant",
                "collection_name": "test_collection",
            },
            "indexing": {
                "include_source_metadata": True,
                "include_page_number": True,
            },
        },
    }

    class FakeEmbedder:
        def embed(self, texts):
            return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(pipeline, "get_rag_config", lambda: configuration)
    monkeypatch.setattr(pipeline, "get_embedder", lambda **kwargs: FakeEmbedder())

    collection_calls = []
    indexed_chunks = []

    def fake_ensure_collection(**kwargs):
        collection_calls.append(kwargs)

    def fake_upsert_chunks(chunks, embeddings, collection_name, batch_size):
        assert len(chunks) == len(embeddings)
        assert collection_name == "test_collection"
        indexed_chunks.extend(chunks)
        return len(chunks)

    monkeypatch.setattr(qdrant_client, "ensure_collection", fake_ensure_collection)
    monkeypatch.setattr(qdrant_client, "upsert_chunks", fake_upsert_chunks)

    indexed_count = pipeline.run_ingest()

    assert indexed_count == len(indexed_chunks)
    assert indexed_count > 0
    assert len(collection_calls) == 1
    assert collection_calls[0]["vector_size"] == 2
    assert all(chunk["strategy"] == "parent-child" for chunk in indexed_chunks)
    assert all(chunk["parent_text"] for chunk in indexed_chunks)
    assert all(chunk["parent_id"] for chunk in indexed_chunks)
    assert all(chunk["url"] == "data/faq/faq.md" for chunk in indexed_chunks)


def test_delete_collection_removes_existing_collection(monkeypatch):
    class FakeQdrantClient:
        def __init__(self):
            self.deleted_collection = None

        def delete_collection(self, collection_name):
            self.deleted_collection = collection_name
            return True

    client = FakeQdrantClient()
    monkeypatch.setattr(ingest_to_qdrant, "collection_exists", lambda name: True)
    monkeypatch.setattr(ingest_to_qdrant, "get_qdrant_client", lambda: client)

    assert ingest_to_qdrant.delete_collection("test_collection") is True
    assert client.deleted_collection == "test_collection"


def test_delete_collection_does_not_delete_missing_collection(monkeypatch):
    monkeypatch.setattr(ingest_to_qdrant, "collection_exists", lambda name: False)

    assert ingest_to_qdrant.delete_collection("missing_collection") is False


def test_qdrant_retriever_uses_langchain_hook_and_deduplicates_parent_chunks(
    monkeypatch,
):
    search_calls = []

    def fake_search_chunk(query_vector, top_k, score_threshold):
        search_calls.append((query_vector, top_k, score_threshold))
        return [
            {
                "chunk_text": "child one",
                "parent_text": "parent text",
                "parent_id": "parent-1",
                "url": "faq.md",
                "score": 0.9,
            },
            {
                "chunk_text": "child two",
                "parent_text": "parent text",
                "parent_id": "parent-1",
                "url": "faq.md",
                "score": 0.8,
            },
        ]

    monkeypatch.setattr(rag_service, "search_chunk", fake_search_chunk)
    retriever = rag_service.QdrantRetriever(
        embedder=HashEmbedder(dimensions=8),
        top_k=3,
        score_threshold=0.25,
    )

    documents = retriever.invoke("how do I get a refund?")

    assert len(documents) == 1
    assert documents[0].page_content == "parent text"
    assert documents[0].metadata["child_text"] == "child one"
    assert search_calls[0][1:] == (3, 0.25)
