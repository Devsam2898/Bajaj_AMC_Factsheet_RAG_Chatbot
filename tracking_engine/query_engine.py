"""
RAG pipeline with Gemini for both local and cloud modes.
- Local mode: Gemini LLM + Gemini embeddings + Chroma (default)
- Cloud mode: Gemini LLM + Gemini embeddings + Qdrant
"""

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain.schema import SystemMessage, HumanMessage
except ImportError:
    ChatGoogleGenerativeAI = None
    SystemMessage = None
    HumanMessage = None

from template.embeddings_store import embeddings_store
from operations.conversation_memory import conversation_manager
from template.config import settings
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


class QueryEngine:
    """
    RAG pipeline: Retrieve → Rerank → Generate
    Uses Gemini for LLM in both local and cloud modes
    """

    def __init__(self):
        self.reranker_tokenizer = None
        self.reranker_model = None
        self.google_llm = None
        self.inference_mode = settings.INFERENCE_MODE.lower()

        self._init_models()

    def _init_models(self):
        """Initialize reranker and Gemini LLM"""

        # --- Reranker (always needed) ---
        logger.info(f"Loading reranker: {settings.RERANKER_MODEL}")
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(
            settings.RERANKER_MODEL
        )
        self.reranker_model = AutoModelForSequenceClassification.from_pretrained(
            settings.RERANKER_MODEL
        )
        self.reranker_model.eval()
        logger.info("Reranker loaded")

        # Initialize Gemini (used in both modes)
        self._ensure_google_llm()
        vector_store = 'Chroma' if self.inference_mode == 'local' else 'Qdrant'
        logger.info(f"Inference mode: {self.inference_mode} (Gemini + {vector_store})")

    def retrieve_and_answer(
        self,
        query: str,
        conversation_id: Optional[str] = None,
        include_history: bool = True,
        inference_mode: Optional[str] = None,
        cloud_provider: Optional[str] = None,  # Deprecated, kept for API compatibility
        top_k: Optional[int] = None,
        rerank_top_n: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None
    ) -> Dict:
        """Main RAG pipeline"""

        # Step 1: Conversation context
        conversation = None
        context_history = ""
        if conversation_id and include_history:
            conversation = conversation_manager.get_conversation(conversation_id)
            context_history = conversation.get_context_string(max_turns=3)

        # Step 2: Vector search
        retrieval_k = top_k or settings.TOP_K
        logger.info(f"🔍 Searching top {retrieval_k} for: {query}")
        hits = embeddings_store.search(query, top_k=retrieval_k)

        if not hits:
            return {
                "answer": "I couldn't find relevant information in the factsheets.",
                "citations": [],
                "num_sources": 0,
                "cached": False
            }

        # Step 3: Rerank
        rerank_limit = rerank_top_n or settings.RERANK_TOP_N
        reranked = self._rerank_documents(query, hits, rerank_limit)

        # Step 4: Build context
        context = self._build_context(reranked)

        # Step 5: Generate answer with Gemini
        answer = self._generate_answer(
            query,
            context,
            context_history,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens
        )

        # Step 6: Save conversation
        if conversation:
            retrieved_texts = [r["text"][:100] for r in reranked]
            conversation.add_turn(query, answer, retrieved_texts)

        return {
            "answer": answer,
            "citations": [r["metadata"] for r in reranked],
            "num_sources": len(reranked),
            "cached": False
        }

    def _rerank_documents(
        self,
        query: str,
        hits: List[Dict],
        rerank_top_n: Optional[int] = None
    ) -> List[Dict]:
        """Rerank using cross-encoder"""

        limit = rerank_top_n or settings.RERANK_TOP_N

        if len(hits) <= limit:
            return hits

        try:
            # Create query-document pairs
            pairs = [[query, hit["text"]] for hit in hits]

            # Batch encode
            inputs = self.reranker_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )

            with torch.no_grad():
                scores = self.reranker_model(**inputs).logits.squeeze(-1)

            # Sort by reranker scores
            scores_list = scores.cpu().numpy().tolist()
            ranked = sorted(
                zip(hits, scores_list),
                key=lambda x: x[1],
                reverse=True
            )[:limit]

            return [r[0] for r in ranked]

        except Exception as e:
            logger.error(f"Reranking failed: {e}")
            return hits[:limit]

    @staticmethod
    def _build_context(documents: List[Dict]) -> str:
        """Build context string from documents"""
        context_parts = []

        for idx, doc in enumerate(documents, 1):
            text = doc["text"]
            meta = doc["metadata"]

            source_info = f"[Source {idx}: Page {meta.get('page_number', 'N/A')}]"
            context_parts.append(f"{source_info}\n{text}")

        return "\n\n---\n\n".join(context_parts)

    def _generate_answer(
        self,
        query: str,
        context: str,
        conversation_history: str = "",
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_new_tokens: Optional[int] = None
    ) -> str:
        """Generate answer using Gemini"""

        # Build prompt
        system_prompt = (
            "You are a helpful financial assistant analyzing AMC mutual fund factsheets. "
            "Answer questions accurately based on the provided context. "
            "If the answer isn't in the context, say so clearly. "
            "Be concise and specific. Cite page numbers when relevant."
        )

        user_content = f"""Context from factsheets:
{context}

Question: {query}

Provide a clear, accurate answer based solely on the context above."""

        if conversation_history:
            user_content = f"Previous conversation:\n{conversation_history}\n\n{user_content}"

        generation_temperature = temperature if temperature is not None else settings.TEMPERATURE
        generation_top_p = top_p if top_p is not None else settings.TOP_P
        generation_max_new_tokens = max_new_tokens if max_new_tokens is not None else settings.MAX_NEW_TOKENS

        # Use Gemini for generation
        self._ensure_google_llm()

        if not self.google_llm:
            raise RuntimeError("Google Generative AI client is not initialized")

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content)
        ]

        # Use configured parameters from initialization
        response = self.google_llm.invoke(messages)

        content = getattr(response, "content", response)
        if isinstance(content, list):
            assembled = []
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    assembled.append(part["text"])
                elif hasattr(part, "text"):
                    assembled.append(part.text)
                else:
                    assembled.append(str(part))
            answer = "\n".join(assembled)
        else:
            answer = str(content)

        return answer.strip()

    def _ensure_google_llm(self):
        """Initialize Google Generative AI client (lazy loading)"""
        if self.google_llm is not None:
            return

        if ChatGoogleGenerativeAI is None or SystemMessage is None or HumanMessage is None:
            raise ImportError(
                "langchain-google-genai must be installed. Run: pip install langchain-google-genai"
            )

        if not settings.GOOGLE_API_KEY:
            raise RuntimeError("GOOGLE_API_KEY environment variable is required")

        logger.info(f"Initializing Google Generative AI model: {settings.GOOGLE_GENAI_MODEL}")
        self.google_llm = ChatGoogleGenerativeAI(
            model=settings.GOOGLE_GENAI_MODEL,
            convert_system_message_to_human=True
        )


# Singleton instance
query_engine = QueryEngine()
