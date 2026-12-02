# Enterprise Knowledge Base RAG

A Retrieval-Augmented Generation (RAG) application that answers questions
about company documents using semantic search and a local LLM.

## Quick Start

### 1. Install dependencies

```bash
conda activate ml
pip install -r requirements.txt
```

### 2. Ingest documents

This downloads the official matched EnterpriseRAG-Bench document split,
chunks it, generates embeddings, and stores everything in a local Qdrant
vector database. The Hugging Face download is cached locally after first use.

```bash
python main.py ingest
```

The legacy Confluence-only files are retained but are not compatible with the
full benchmark. To ingest them only for an offline demo, use
`python main.py ingest --local`.

### 3. Ask questions

**Interactive mode:**

```bash
python main.py
```

**One-shot:**

```bash
python main.py ask "What is the access request process?"
```

**Inspect the retrieval stages:**

```bash
python main.py compare "What is the access request process?"
```

This prints dense-vector, BM25 keyword, RRF-fused, and cross-encoder-reranked
results so ranking changes can be inspected.

### 4. Evaluate retrieval

Validate that the benchmark document labels match the local corpus before
trusting any metric:

```bash
python -m evaluation.evaluate --validate-only
```

After alignment is valid, compare dense, hybrid, and reranked retrieval on the
benchmark. Results are saved under `evaluation/results/`.

```bash
python -m evaluation.evaluate
```

For a small smoke test, use `--limit 20`. Add `--with-answers` to generate
answers with Ollama and calculate deterministic completeness/grounding
diagnostics. `--ragas-export` writes generated answers as Ragas-compatible
single-turn samples for LLM-judged faithfulness and answer correctness.

Use a standard instruction-following Ollama model as the judge (rather than
the answering model) to calculate those Ragas metrics:

```bash
python -m evaluation.ragas_eval --model qwen3:8b
```

## Project Structure

```text
enterprise-rag/
│
├── data/
│   ├── raw/confluence/documents/    # 5,000 Confluence .txt files
│   └── questions.jsonl              # 500 benchmark questions
│
├── src/
│   ├── config.py          # Paths, model names, parameters
│   ├── ingest.py          # Load documents and extract text
│   ├── chunking.py        # Token-based document chunking
│   ├── embeddings.py      # Generate embeddings (BGE model)
│   ├── vector_store.py    # Qdrant vector database operations
│   ├── retrieval.py       # Semantic search
│   ├── reranking.py       # Reranking (Phase 2)
│   └── generator.py       # Ollama LLM integration
│   └── rag.py             # RAG pipeline orchestrator
│
├── evaluation/
│   └── evaluate.py        # Retrieval metrics (Recall@K, MRR)
│
├── main.py                # CLI entry point
├── requirements.txt
└── README.md
```

## Technology Stack

| Component        | Technology                              |
|------------------|-----------------------------------------|
| Embeddings       | BGE-base-en-v1.5 (via SentenceTransformers) |
| Vector database  | Qdrant (local file storage)             |
| LLM              | Ollama + qwen3.5-abliterated:9b         |
| Chunking         | Token-based with transformers tokenizer |

## Development Phases

- [x] **Phase 1** — Basic RAG (vector search + Ollama)
- [ ] **Phase 2** — Hybrid retrieval (BM25 + RRF + cross-encoder)
- [ ] **Phase 3** — Evaluation (Ragas + benchmark)
- [ ] **Phase 4** — FastAPI backend
- [ ] **Phase 5** — Observability + Docker deployment
