"""
main.py — Command-line interface for the Enterprise RAG application.

Usage
-----
    python main.py                        # interactive Q&A mode
    python main.py ingest                 # ingest documents into Qdrant
    python main.py ask "your question"    # one-shot question
"""

import sys
import time


def run_ingest():
    """
    Full ingestion pipeline: load → chunk → embed → index.

    This needs to run once (or whenever documents change) before
    you can ask questions.
    """
    from src.ingest import load_documents
    from src.chunking import chunk_all_documents
    from src.bm25 import build_index
    from src.embeddings import embed_texts
    from src.vector_store import get_client, create_collection, index_chunks

    # Step 1: Load documents
    print("=" * 60)
    print("STEP 1: Loading documents")
    print("=" * 60)
    documents = load_documents()

    # Step 2: Chunk documents
    print("\n" + "=" * 60)
    print("STEP 2: Chunking documents")
    print("=" * 60)
    chunks = chunk_all_documents(documents)

    # Step 3: Generate embeddings
    print("\n" + "=" * 60)
    print("STEP 3: Generating embeddings")
    print("=" * 60)
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embed_texts(texts)
    print(f"[embeddings] Generated {embeddings.shape[0]} embeddings "
          f"of dimension {embeddings.shape[1]}")

    # Step 4: Index in Qdrant
    print("\n" + "=" * 60)
    print("STEP 4: Indexing in Qdrant")
    print("=" * 60)
    client = get_client()
    create_collection(client)
    index_chunks(client, chunks, embeddings)
    build_index(chunks)

    print("\n" + "=" * 60)
    print("✓ Ingestion complete!")
    print("=" * 60)


def run_ask(question: str):
    """Answer a single question using the RAG pipeline."""
    from src.rag import ask

    print(f"\nQuestion: {question}\n")
    start = time.time()
    result = ask(question)
    elapsed = time.time() - start

    print(f"Answer:\n{result['answer']}\n")
    print(f"--- Metadata ---")
    print(f"Chunks retrieved : {result['num_chunks_retrieved']}")
    print(f"Chunks used      : {result['num_chunks_used']}")
    print(f"Time             : {elapsed:.1f}s")
    print(f"\nSources:")
    for s in result["sources"]:
        print(f"  • {s['title']} (score: {s['score']:.4f})")


def run_compare(question: str):
    """Print dense, keyword, fused, and reranked results for inspection."""
    from src.retrieval import compare_retrieval
    from src.reranking import rerank

    stages = compare_retrieval(question)
    stages["reranked"] = rerank(question, stages["hybrid"])
    print(f"\nQuestion: {question}")
    for name, results in stages.items():
        print(f"\n--- {name.upper()} ---")
        for rank, result in enumerate(results[:5], start=1):
            print(f"{rank}. {result['title']} (score: {result['score']:.4f})")


def run_interactive():
    """Interactive Q&A loop."""
    from src.rag import ask

    print("=" * 60)
    print("Enterprise RAG — Interactive Mode")
    print("Type your question and press Enter.")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    while True:
        try:
            question = input("\n📝 Question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        start = time.time()
        result = ask(question)
        elapsed = time.time() - start

        print(f"\n💡 Answer:\n{result['answer']}")
        print(f"\n📎 Sources:")
        for s in result["sources"]:
            print(f"   • {s['title']}")
        print(f"\n⏱  {elapsed:.1f}s | "
              f"{result['num_chunks_retrieved']} retrieved → "
              f"{result['num_chunks_used']} used")


def main():
    if len(sys.argv) < 2:
        # No arguments → interactive mode
        run_interactive()
        return

    command = sys.argv[1].lower()

    if command == "ingest":
        run_ingest()
    elif command == "ask":
        if len(sys.argv) < 3:
            print("Usage: python main.py ask \"your question here\"")
            sys.exit(1)
        question = " ".join(sys.argv[2:])
        run_ask(question)
    elif command == "compare":
        if len(sys.argv) < 3:
            print("Usage: python main.py compare \"your question here\"")
            sys.exit(1)
        run_compare(" ".join(sys.argv[2:]))
    else:
        print(f"Unknown command: {command}")
        print("Usage:")
        print("  python main.py              # interactive mode")
        print("  python main.py ingest       # ingest documents")
        print("  python main.py ask \"...\"    # one-shot question")
        print("  python main.py compare \"...\" # compare retrieval stages")
        sys.exit(1)


if __name__ == "__main__":
    main()
