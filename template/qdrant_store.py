"""Qdrant vector store backed by Gemini embeddings."""

import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

from langchain.docstore.document import Document
from langchain_community.vectorstores import Qdrant as LangchainQdrant
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from template.config import settings

logger = logging.getLogger(__name__)


class QdrantEmbeddingsStore:
    """Embed and retrieve chunks using Google Gemini embeddings with Qdrant."""

    def __init__(self) -> None:
        self.embedding_model: GoogleGenerativeAIEmbeddings = self._init_embedding_model()
        self.client: QdrantClient = self._init_client()
        self.vectorstore: LangchainQdrant = self._init_vectorstore()

    @staticmethod
    def _init_embedding_model() -> GoogleGenerativeAIEmbeddings:
        if not settings.GOOGLE_API_KEY:
            raise RuntimeError(
                "GOOGLE_API_KEY environment variable must be set to use Gemini embeddings"
            )

        logger.info(
            "Loading Google Generative AI embeddings model: %s",
            settings.GOOGLE_EMBED_MODEL,
        )

        return GoogleGenerativeAIEmbeddings(
            model=settings.GOOGLE_EMBED_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )

    @staticmethod
    def _init_client() -> QdrantClient:
        """Initialize Qdrant client."""
        logger.info("Connecting to Qdrant at %s", settings.QDRANT_URL)

        if settings.QDRANT_API_KEY:
            client = QdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
            )
        else:
            client = QdrantClient(url=settings.QDRANT_URL)

        # Create collection if it doesn't exist
        collections = client.get_collections().collections
        collection_names = [col.name for col in collections]

        if settings.QDRANT_COLLECTION not in collection_names:
            logger.info("Creating Qdrant collection: %s", settings.QDRANT_COLLECTION)
            client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=settings.QDRANT_VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )
        else:
            logger.info("Using existing Qdrant collection: %s", settings.QDRANT_COLLECTION)

        return client

    def _init_vectorstore(self) -> LangchainQdrant:
        """Initialize Langchain Qdrant wrapper."""
        return LangchainQdrant(
            client=self.client,
            collection_name=settings.QDRANT_COLLECTION,
            embeddings=self.embedding_model,
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------
    def upsert_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        if not chunks:
            return 0

        documents: List[Document] = []
        ids: List[str] = []

        for chunk in chunks:
            text = chunk.get("text", "").strip()
            metadata = chunk.get("meta", {}).copy()
            if not text:
                continue

            chunk_id = metadata.get("chunk_id") or str(uuid.uuid4())
            metadata["chunk_id"] = chunk_id

            sanitized_metadata: Dict[str, Any] = {}
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    sanitized_metadata[key] = value
                else:
                    sanitized_metadata[key] = str(value)

            documents.append(Document(page_content=text, metadata=sanitized_metadata))
            ids.append(chunk_id)

        if not documents:
            return 0

        logger.info("Embedding %d chunks with Gemini and indexing to Qdrant", len(documents))

        try:
            self.vectorstore.add_documents(documents=documents, ids=ids)
        except Exception as exc:
            logger.error("Failed to add documents to Qdrant: %s", exc)
            raise

        logger.info("Indexed %d chunks to Qdrant", len(documents))
        return len(documents)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        boost_tables: bool = True,
    ) -> List[Dict[str, Any]]:
        del filter_dict  # Not implemented yet

        if not query:
            return []

        limit = top_k or settings.TOP_K
        fetch_limit = max(limit * 2, limit)

        try:
            docs_with_scores = self.vectorstore.similarity_search_with_score(
                query,
                k=fetch_limit,
            )
        except Exception as exc:
            logger.error("Similarity search failed: %s", exc)
            return []

        reranked = self._rerank_results(docs_with_scores, query, limit, boost_tables)

        results: List[Dict[str, Any]] = []
        for score, doc in reranked:
            metadata = (doc.metadata or {}).copy()
            results.append(
                {
                    "id": metadata.get("chunk_id"),
                    "score": score,
                    "text": doc.page_content,
                    "metadata": metadata,
                }
            )

        logger.info("Found %d results for query: %s", len(results), query[:50])
        return results

    def search_with_context(
        self,
        query: str,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        results = self.search(query, top_k)

        for result in results:
            metadata = result.get("metadata", {})
            context_parts: List[str] = []

            if "context" in metadata:
                context_parts.append(f"Context: {metadata['context']}")

            table_type = metadata.get("table_type")
            if isinstance(table_type, list) and table_type:
                context_parts.append(f"Table type: {', '.join(table_type)}")

            if context_parts:
                result["text"] = "\n".join(context_parts) + "\n\n" + result["text"]

        return results

    def _rerank_results(
        self,
        docs_with_scores: List[Tuple[Document, float]],
        query: str,
        top_k: int,
        boost_tables: bool,
    ) -> List[Tuple[float, Document]]:
        query_lower = query.lower()
        is_numerical_query = any(
            term in query_lower
            for term in ["%", "percent", "return", "ratio", "nav", "allocation"]
        )
        is_personnel_query = any(
            term in query_lower for term in ["manager", "ceo", "team", "who"]
        )

        scored: List[Tuple[float, Document]] = []
        for doc, similarity_score in docs_with_scores:
            metadata = doc.metadata or {}
            element_type = metadata.get("element_type", "")
            adjusted_score = similarity_score

            if boost_tables and is_numerical_query and element_type == "table":
                if metadata.get("contains_numbers") or metadata.get(
                    "contains_percentages"
                ):
                    adjusted_score *= 1.3

            if boost_tables and is_personnel_query and element_type == "table":
                table_types = metadata.get("table_type", []) or []
                if "personnel" in table_types:
                    adjusted_score *= 1.5

            searchable = metadata.get("searchable_keywords")
            if searchable:
                matches = sum(
                    1 for keyword in query_lower.split() if keyword in searchable.lower()
                )
                if matches:
                    adjusted_score *= 1 + 0.1 * matches

            scored.append((adjusted_score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------
    def delete_by_doc_id(self, doc_id: str) -> bool:
        if not doc_id:
            return False

        try:
            # Qdrant uses filter-based deletion
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            self.client.delete(
                collection_name=settings.QDRANT_COLLECTION,
                points_filter=Filter(
                    must=[
                        FieldCondition(
                            key="metadata.doc_id",
                            match=MatchValue(value=doc_id),
                        )
                    ]
                ),
            )
            logger.info("Deleted chunks for doc_id=%s", doc_id)
            return True
        except Exception as exc:
            logger.error("Failed to delete doc %s: %s", doc_id, exc)
            return False

    def get_collection_info(self) -> Dict[str, Any]:
        try:
            collection_info = self.client.get_collection(settings.QDRANT_COLLECTION)
            return {
                "name": settings.QDRANT_COLLECTION,
                "documents": collection_info.points_count,
                "vector_size": collection_info.config.params.vectors.size,
                "distance": collection_info.config.params.vectors.distance,
            }
        except Exception as exc:
            logger.error("Failed to fetch Qdrant stats: %s", exc)
            return {}

    def diagnose_storage(self, sample_size: int = 5) -> None:
        try:
            from qdrant_client.models import FieldCondition, Filter

            # Scroll through first few points
            points, _ = self.client.scroll(
                collection_name=settings.QDRANT_COLLECTION,
                limit=sample_size,
                with_payload=True,
                with_vectors=False,
            )

            for idx, point in enumerate(points, 1):
                logger.info("\n--- Sample Chunk %d ---", idx)
                logger.info("ID: %s", point.id)
                payload = point.payload or {}
                logger.info("Page: %s", payload.get("metadata", {}).get("page_number"))
                logger.info("Type: %s", payload.get("metadata", {}).get("element_type"))
                page_content = payload.get("page_content", "")
                logger.info("Text length: %d", len(page_content))
                logger.info("Preview: %s", page_content[:200])
        except Exception as exc:
            logger.error("Diagnostics failed: %s", exc)

    def reset(self) -> None:
        try:
            self.client.delete_collection(collection_name=settings.QDRANT_COLLECTION)
            logger.info("Deleted Qdrant collection: %s", settings.QDRANT_COLLECTION)

            # Recreate collection
            self.client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=VectorParams(
                    size=settings.QDRANT_VECTOR_SIZE,
                    distance=Distance.COSINE,
                ),
            )
            logger.info("Recreated Qdrant collection: %s", settings.QDRANT_COLLECTION)

            # Reinitialize vectorstore
            self.vectorstore = self._init_vectorstore()
        except Exception as exc:
            logger.error("Failed to reset Qdrant collection: %s", exc)


__all__ = ["QdrantEmbeddingsStore"]
