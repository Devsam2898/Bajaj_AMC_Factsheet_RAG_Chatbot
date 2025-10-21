"""Vector store factory - supports both Chroma (local) and Qdrant (cloud)."""

import logging
from typing import Any, Dict, List, Optional

from template.config import settings

logger = logging.getLogger(__name__)


def _get_vector_store():
    """Factory function to get the appropriate vector store based on config."""
    # Determine vector store based on inference mode
    if settings.INFERENCE_MODE.lower() == 'local':
        vector_store = 'chroma'
    else:  # cloud mode
        vector_store = 'qdrant'

    logger.info(f"Initializing vector store for {settings.INFERENCE_MODE} mode: {vector_store}")

    if vector_store == 'qdrant':
        from template.qdrant_store import QdrantEmbeddingsStore
        return QdrantEmbeddingsStore()
    else:
        from template.chroma_store import ChromaEmbeddingsStore
        return ChromaEmbeddingsStore()


# Singleton instance - initialized based on config
embeddings_store = _get_vector_store()


def upsert_chunks(chunks: List[Dict[str, Any]]) -> int:
    return embeddings_store.upsert_chunks(chunks)


def search(query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
    return embeddings_store.search_with_context(query, top_k)


__all__ = [
    "embeddings_store",
    "upsert_chunks",
    "search",
]
