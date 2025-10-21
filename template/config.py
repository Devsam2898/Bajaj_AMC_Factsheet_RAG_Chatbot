import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    # ============ LlamaParse Settings ============
    USE_LLAMAPARSE: bool = False  # Toggle between LlamaParse and local parsing (disabled due to dependency conflicts)
    LLAMAPARSE_API_KEY: str = os.getenv("LLAMAPARSE_API_KEY", "")

    # ============ Inference Mode Configuration ============
    # Mode selection:
    # - 'local': Gemini LLM + Gemini embeddings + Chroma vector store (DEFAULT)
    # - 'cloud': Gemini LLM + Gemini embeddings + Qdrant vector store
    INFERENCE_MODE: str = os.getenv('INFERENCE_MODE', 'local')  # Options: local, cloud

    # Google Generative AI (used in both modes)
    GOOGLE_GENAI_MODEL: str = os.getenv('GOOGLE_GENAI_MODEL', 'gemini-2.0-flash-exp')
    GOOGLE_API_KEY: str = os.getenv('GOOGLE_API_KEY', '')
    GOOGLE_EMBED_MODEL: str = os.getenv('GOOGLE_EMBED_MODEL', 'models/text-embedding-004')

    # ============ Vector Store Configuration ============
    # Chroma (Local mode - default)
    CHROMA_PERSIST_DIR: Path = Path(os.getenv('CHROMA_PERSIST_DIR', './chroma_db'))
    CHROMA_COLLECTION: str = os.getenv('CHROMA_COLLECTION', 'factsheets')

    # Qdrant (Cloud mode)
    QDRANT_URL: str = os.getenv('QDRANT_URL', 'http://localhost:6333')
    QDRANT_API_KEY: str = os.getenv('QDRANT_API_KEY', '')
    QDRANT_COLLECTION: str = os.getenv('QDRANT_COLLECTION', 'factsheets')
    QDRANT_VECTOR_SIZE: int = 768  # Gemini embedding dimension

    # ============ Embedding Configuration ============
    EMBED_BATCH_SIZE: int = 32

    # ============ Reranker Configuration ============
    RERANKER_MODEL: str = os.getenv('RERANKER_MODEL', 'BAAI/bge-reranker-base')
    RERANKER_BATCH_SIZE: int = 16

    # ============ LLM Configuration (Legacy - not used with Gemini) ============
    LLAMA_MODEL: str = os.getenv('LLAMA_MODEL', 'meta-llama/Llama-3.1-8B-Instruct')
    LLAMA_DEVICE: str = os.getenv('LLAMA_DEVICE', 'cuda')

    # Quantization settings (4-bit for efficiency)
    USE_4BIT_QUANT: bool = os.getenv('USE_4BIT_QUANT', 'true').lower() == 'true'
    BNB_4BIT_COMPUTE_DTYPE: str = 'float16'
    BNB_4BIT_QUANT_TYPE: str = 'nf4'

    # Generation parameters
    MAX_NEW_TOKENS: int = int(os.getenv('MAX_NEW_TOKENS', 512))
    TEMPERATURE: float = float(os.getenv('TEMPERATURE', 0.3))
    TOP_P: float = float(os.getenv('TOP_P', 0.9))

    # ============ Chunking Configuration ============
    CHUNK_SIZE: int = int(os.getenv('CHUNK_SIZE', 512))
    CHUNK_OVERLAP: int = int(os.getenv('CHUNK_OVERLAP', 50))

    # ============ Retrieval Configuration ============
    TOP_K: int = int(os.getenv('TOP_K', 50))  # Increased for better reranking
    RERANK_TOP_N: int = int(os.getenv('RERANK_TOP_N', 15))  # Final context size

    # ============ Redis Configuration ============
    REDIS_HOST: str = os.getenv('REDIS_HOST', 'localhost')
    REDIS_PORT: int = int(os.getenv('REDIS_PORT', 6379))
    REDIS_DB: int = int(os.getenv('REDIS_DB', 0))
    REDIS_PASSWORD: str = os.getenv('REDIS_PASSWORD', '')
    CACHE_TTL: int = int(os.getenv('CACHE_TTL', 3600))  # 1 hour

    # ============ Conversation Memory ============
    MAX_HISTORY_TURNS: int = int(os.getenv('MAX_HISTORY_TURNS', 5))
    MEMORY_WINDOW_TOKENS: int = int(os.getenv('MEMORY_WINDOW_TOKENS', 2048))

    # ============ PDF Processing ============
    TEMP_DIR: Path = Path(os.getenv('TEMP_DIR', '/tmp/factsheets'))
    MAX_PDF_SIZE_MB: int = int(os.getenv('MAX_PDF_SIZE_MB', 50))

    # OCR settings (disabled by default for Modal compatibility)
    USE_OCR: bool = os.getenv('USE_OCR', 'false').lower() == 'true'
    OCR_LANG: str = os.getenv('OCR_LANG', 'en')

    # ============ API Configuration ============
    API_TITLE: str = "AMC Factsheet RAG API"
    API_VERSION: str = "2.0.0"
    DEBUG: bool = os.getenv('DEBUG', 'false').lower() == 'true'

    # ============ Hugging Face ============
    HF_TOKEN: str = os.getenv('HF_TOKEN', '')

    class Config:
        env_file = '.env'
        case_sensitive = True


# Singleton instance
settings = Settings()

# Ensure temp directory exists
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
settings.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
