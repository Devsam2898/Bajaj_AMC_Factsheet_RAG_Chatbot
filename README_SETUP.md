# AMC Factsheet RAG Chatbot - Setup Guide

## Overview

This RAG chatbot uses **Gemini** for both LLM and embeddings in two modes:

### Modes

1. **Local Mode (Default)**:
   - LLM: Gemini
   - Embeddings: Gemini
   - Vector Store: Chroma (local file-based)

2. **Cloud Mode**:
   - LLM: Gemini
   - Embeddings: Gemini
   - Vector Store: Qdrant (cloud or self-hosted)

## Setup Instructions

### 1. Install Dependencies

```bash
pip install -r amc_factsheet_rag/requirements.txt
pip install qdrant-client langchain-qdrant
```

### 2. Configure Environment

Edit `template/.env`:

```bash
# Set mode: 'local' (Chroma) or 'cloud' (Qdrant)
INFERENCE_MODE=local

# Google API Key (required for both modes)
GOOGLE_API_KEY="your-google-api-key-here"
GOOGLE_GENAI_MODEL="gemini-2.0-flash-exp"
GOOGLE_EMBED_MODEL="models/text-embedding-004"

# Chroma settings (local mode)
CHROMA_PERSIST_DIR="./chroma_db"
CHROMA_COLLECTION="factsheets"

# Qdrant settings (cloud mode - optional)
QDRANT_URL="http://localhost:6333"
QDRANT_API_KEY=""
QDRANT_COLLECTION="factsheets"
```

### 3. Start Qdrant (Optional - only for cloud mode)

```bash
# Start Qdrant with Docker
docker run -d -p 6333:6333 -p 6334:6334 --name qdrant qdrant/qdrant:latest
```

## Running the Application

### Start the API Server

```bash
cd tracking_engine
python main.py
```

The server will start on `http://localhost:8000`

### Test with curl

```bash
# Run the test script
./test_api.sh
```

Or test manually:

```bash
# Health check
curl http://localhost:8000/health | jq '.'

# Query endpoint (local mode)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the investment objective?",
    "use_cache": false,
    "inference_mode": "local"
  }' | jq '.'

# Query endpoint (cloud mode with Qdrant)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the investment objective?",
    "use_cache": false,
    "inference_mode": "cloud"
  }' | jq '.'
```

## Ingest PDF Documents

```bash
# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@/path/to/factsheet.pdf" \
  -F "doc_id=doc_001"
```

## API Endpoints

- `GET /` - Root endpoint
- `GET /health` - Health check
- `POST /ingest` - Ingest PDF documents
- `POST /query` - Query the RAG system
- `GET /collection/stats` - Get vector store statistics
- `DELETE /document/{doc_id}` - Delete a document
- `POST /collection/clear` - Clear all data

## Query Parameters

```json
{
  "query": "Your question here",
  "conversation_id": "optional-conversation-id",
  "use_cache": true,
  "include_history": true,
  "inference_mode": "local",  // or "cloud"
  "top_k": 50,
  "rerank_top_n": 15,
  "temperature": 0.3,
  "top_p": 0.9,
  "max_new_tokens": 512
}
```

## Architecture

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────┐
│      FastAPI (main.py)          │
└──────┬──────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│   QueryEngine                   │
│   - Retrieve (embeddings_store) │
│   - Rerank (BGE reranker)       │
│   - Generate (Gemini)           │
└──────┬──────────────────────────┘
       │
       ├──────────────┬──────────────┐
       ▼              ▼              ▼
┌──────────┐  ┌──────────┐  ┌──────────┐
│  Chroma  │  │  Qdrant  │  │  Gemini  │
│  (Local) │  │ (Cloud)  │  │   LLM    │
└──────────┘  └──────────┘  └──────────┘
```

## Switching Modes

### To switch to Cloud mode:

1. Start Qdrant: `docker run -d -p 6333:6333 qdrant/qdrant:latest`
2. Update `.env`: `INFERENCE_MODE=cloud`
3. Restart the server

### To switch back to Local mode:

1. Update `.env`: `INFERENCE_MODE=local`
2. Restart the server

## Troubleshooting

### Docker not running
- Make sure Docker Desktop is running before starting Qdrant
- Or skip cloud mode and use local mode with Chroma

### Google API Key issues
- Get your API key from https://ai.google.dev/
- Make sure it's properly set in `.env`

### Import errors
- Run `pip install langchain-google-genai qdrant-client langchain-qdrant`
- Make sure all dependencies are installed

## Notes

- Local mode (Chroma) doesn't require Docker or external services
- Cloud mode (Qdrant) requires Qdrant to be running
- Both modes use Gemini for LLM and embeddings
- Data is not automatically synced between Chroma and Qdrant - you need to ingest separately for each mode
