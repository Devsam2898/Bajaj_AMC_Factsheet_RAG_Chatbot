"""Chroma vector store with Gemini embeddings for local mode."""

import logging
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from template.config import settings

logger = logging.getLogger(__name__)


class ChromaEmbeddingsStore:
    """Local embeddings store using Gemini embeddings with Chroma."""

    def __init__(self) -> None:
        self.embedding_model = self._init_embedding_model()
        self.vectorstore: Chroma = self._init_vectorstore(self.embedding_model)

    @staticmethod
    def _init_embedding_model():
        """Initialize Gemini embedding model for local use."""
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
    def _init_vectorstore(
        embedding_model,
    ) -> Chroma:
        persist_dir = Path(settings.CHROMA_PERSIST_DIR)
        persist_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Initializing Chroma collection '%s' at %s",
            settings.CHROMA_COLLECTION,
            persist_dir,
        )

        return Chroma(
            collection_name=settings.CHROMA_COLLECTION,
            embedding_function=embedding_model,
            persist_directory=str(persist_dir),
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

        logger.info("Embedding %d chunks with Gemini", len(documents))

        try:
            self.vectorstore.add_documents(documents=documents, ids=ids)
        except Exception as exc:
            logger.error("Failed to add documents to Chroma: %s", exc)
            raise
        self.vectorstore.persist()

        logger.info("Indexed %d chunks", len(documents))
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
        del filter_dict  # Not supported in Chroma path yet

        if not query:
            return []

        limit = top_k or settings.TOP_K
        fetch_limit = max(limit * 2, limit)

        try:
            docs_with_scores = self.vectorstore.similarity_search_with_score(
                query,
                k=fetch_limit,
            )
        except Exception as exc:  # pragma: no cover - defensive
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
            self.vectorstore._collection.delete(where={"doc_id": doc_id})
            self.vectorstore.persist()
            logger.info("Deleted chunks for doc_id=%s", doc_id)
            return True
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Failed to delete doc %s: %s", doc_id, exc)
            return False

    def get_collection_info(self) -> Dict[str, Any]:
        try:
            count = self.vectorstore._collection.count()
            return {
                "name": settings.CHROMA_COLLECTION,
                "documents": count,
                "persist_directory": str(settings.CHROMA_PERSIST_DIR),
            }
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Failed to fetch Chroma stats: %s", exc)
            return {}

    def diagnose_storage(self, sample_size: int = 5) -> None:
        try:
            sample = self.vectorstore._collection.get(
                limit=sample_size,
                include=["documents", "metadatas", "ids"],
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Diagnostics failed: %s", exc)
            return

        ids = sample.get("ids", [])
        docs = sample.get("documents", [])
        metas = sample.get("metadatas", [])

        for idx, chunk_id in enumerate(ids):
            metadata = metas[idx] if idx < len(metas) else {}
            document = docs[idx] if idx < len(docs) else ""
            logger.info("\n--- Sample Chunk %d ---", idx + 1)
            logger.info("ID: %s", chunk_id)
            logger.info("Page: %s", metadata.get("page_number"))
            logger.info("Type: %s", metadata.get("element_type"))
            logger.info("Text length: %d", len(document))
            logger.info("Preview: %s", document[:200])

    def reset(self) -> None:
        try:
            if settings.CHROMA_PERSIST_DIR.exists():
                for entry in settings.CHROMA_PERSIST_DIR.iterdir():
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
            self.vectorstore = self._init_vectorstore(self.embedding_model)
            logger.info("Chroma collection reset: %s", settings.CHROMA_COLLECTION)
        except Exception as exc:  # pragma: no cover - defensive
            logger.error("Failed to reset Chroma collection: %s", exc)


__all__ = ["ChromaEmbeddingsStore"]
