"""Convenient command-line entry point for the Qdrant ingestion pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from loguru import logger

# Allow direct execution from the scripts directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.services.ingest_service.pipeline import run_ingest
from src.infrastructure.db.qdrant_client import (
	QDRANT_COLLECTION_NAME,
	collection_exists,
	get_qdrant_client,
)


def delete_collection(collection_name: str | None = None) -> bool:
	"""Delete a collection from the configured Qdrant server.

	Args:
		collection_name: Collection to delete; defaults to the configured
			knowledge-base collection.

	Returns:
		True if the collection was deleted, or False if it did not exist.

	This removes the collection's vectors and payloads. It only happens when
	this function is called; the script's normal command still runs ingestion.
	"""
	name = QDRANT_COLLECTION_NAME if collection_name is None else collection_name
	if not name:
		raise ValueError("A Qdrant collection name must be configured")
	if not collection_exists(name):
		logger.info("Qdrant collection '{}' does not exist; nothing to delete", name)
		return False
	logger.info("Deleting Qdrant collection '{}'", name)
	deleted = get_qdrant_client().delete_collection(collection_name=name)
	if deleted:
		logger.success("Deleted Qdrant collection '{}'", name)
	else:
		logger.warning("Qdrant did not delete collection '{}'", name)
	return deleted


def ingest_to_qdrant() -> int:
	"""Run the configured ingestion pipeline and log its result.

	Args:
		None.

	Returns:
		The number of chunks written to Qdrant.
	"""
	logger.info("Starting Qdrant knowledge-base ingestion")
	indexed_count = run_ingest()
	logger.success("Ingestion complete: {} chunks indexed", indexed_count)
	return indexed_count


if __name__ == "__main__":
	ingest_to_qdrant()
	# delete_collection()
