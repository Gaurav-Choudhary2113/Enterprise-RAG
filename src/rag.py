"""
rag.py — Coordinate the complete RAG pipeline.

This is the main orchestrator that ties together:
    retrieval → reranking → generation

It provides a single ask() function that takes a question and
returns an answer with source citations.
"""

from src.config import TOP_K
from src.retrieval import retrieve
from src.reranking import rerank
from src.generator import generate_answer


def ask(question: str, top_k: int = TOP_K, rerank_top_k: int = 5) -> dict:
    """
    Answer a question using the RAG pipeline.

    Steps
    -----
    1. Retrieve top_k candidate chunks via vector search.
    2. Rerank candidates and keep the best rerank_top_k.
    3. Send the top chunks + question to the LLM.
    4. Return the answer and source citations.

    Parameters
    ----------
    question : str
        The user's natural-language question.
    top_k : int
        Number of chunks to retrieve from the vector store.
    rerank_top_k : int
        Number of chunks to keep after reranking and send to the LLM.

    Returns
    -------
    dict
        {
            "question": str,
            "answer":   str,
            "sources":  list[dict],
            "num_chunks_retrieved": int,
            "num_chunks_used":     int,
        }
    """
    # Step 1: Retrieve
    retrieved = retrieve(question, top_k=top_k)

    # Step 2: Rerank (Phase 1 = pass-through, Phase 2 = cross-encoder)
    top_chunks = rerank(question, retrieved, top_k=rerank_top_k)

    # Step 3: Generate
    result = generate_answer(question, top_chunks)

    return {
        "question":              question,
        "answer":                result["answer"],
        "sources":               result["sources"],
        "num_chunks_retrieved":  len(retrieved),
        "num_chunks_used":       len(top_chunks),
    }


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    test_q = "What is the access request process at Redwood?"
    print(f"Question: {test_q}\n")

    result = ask(test_q)

    print(f"Answer:\n{result['answer']}\n")
    print(f"Chunks retrieved: {result['num_chunks_retrieved']}")
    print(f"Chunks used:      {result['num_chunks_used']}")
    print(f"\nSources:")
    for s in result["sources"]:
        print(f"  - {s['title']} (score: {s['score']:.4f})")
