"""
config.py — Central configuration for the Enterprise RAG application.

All paths, model names, and tunable parameters live here so they can
be changed in one place without touching business logic.
"""

from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────

# Root of the project (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the raw Confluence documents live
DOCS_DIR = PROJECT_ROOT / "data" / "raw" / "confluence" / "documents" / "confluence"

# Benchmark questions for evaluation
QUESTIONS_PATH = PROJECT_ROOT / "data" / "questions.jsonl"

# ──────────────────────────────────────────────
# Embedding model
# ──────────────────────────────────────────────

# BGE-base is a strong general-purpose embedding model (768-dim).
# It was trained with an instruction prefix for queries.
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIMENSION = 768

# When encoding *queries* with BGE, prepend this instruction.
# Document chunks are encoded without a prefix.
EMBEDDING_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ──────────────────────────────────────────────
# Chunking
# ──────────────────────────────────────────────

CHUNK_SIZE = 512          # target tokens per chunk
CHUNK_OVERLAP = 64        # overlapping tokens between consecutive chunks

# ──────────────────────────────────────────────
# Qdrant vector store
# ──────────────────────────────────────────────

# In Phase 1 we use Qdrant in local/file-storage mode (no server needed).
# This directory will hold the Qdrant data files on disk.
QDRANT_PATH = str(PROJECT_ROOT / "qdrant_data")

QDRANT_COLLECTION_NAME = "enterprise_docs"

# Persist the keyword index alongside Qdrant so both retrievers rank the
# exact same chunk records.
BM25_INDEX_PATH = PROJECT_ROOT / "bm25_index.pkl"

# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────

TOP_K = 10  # candidates returned by each retriever before fusion
RRF_K = 60

# ──────────────────────────────────────────────
# LLM (Ollama)
# ──────────────────────────────────────────────

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "huihui_ai/qwen3.5-abliterated:9b"

# Generation parameters
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 1024

# Used only on the small retrieved candidate set, never the whole corpus.
CROSS_ENCODER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
