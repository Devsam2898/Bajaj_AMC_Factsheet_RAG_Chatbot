#!/bin/bash

# Test script for AMC Factsheet RAG API
# Both local (Chroma) and cloud (Qdrant) modes use Gemini

BASE_URL="http://localhost:8000"

echo "========================================="
echo "AMC Factsheet RAG API Test Suite"
echo "========================================="
echo ""

# Test 1: Health check
echo "1. Testing health endpoint..."
curl -s "${BASE_URL}/health" | jq '.'
echo ""

# Test 2: Root endpoint
echo "2. Testing root endpoint..."
curl -s "${BASE_URL}/" | jq '.'
echo ""

# Test 3: Collection stats
echo "3. Getting collection stats..."
curl -s "${BASE_URL}/collection/stats" | jq '.'
echo ""

echo "========================================="
echo "Query Tests"
echo "========================================="
echo ""

# Test 4: Simple query (local mode - Chroma)
echo "4. Testing query with local mode (Chroma + Gemini)..."
curl -s -X POST "${BASE_URL}/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the investment objective?",
    "use_cache": false,
    "inference_mode": "local"
  }' | jq '.'
echo ""

# Test 5: Query with parameters
echo "5. Testing query with custom parameters..."
curl -s -X POST "${BASE_URL}/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Who is the fund manager?",
    "use_cache": false,
    "top_k": 20,
    "rerank_top_n": 5,
    "temperature": 0.5
  }' | jq '.'
echo ""

# Test 6: Query with cloud mode (Qdrant) - if Qdrant is running
echo "6. Testing query with cloud mode (Qdrant + Gemini) - optional..."
echo "   (This requires Qdrant to be running and data to be ingested)"
curl -s -X POST "${BASE_URL}/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the top holdings?",
    "use_cache": false,
    "inference_mode": "cloud"
  }' | jq '.' 2>/dev/null || echo "   Qdrant not available or not configured"
echo ""

echo "========================================="
echo "Test complete!"
echo "========================================="
