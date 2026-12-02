"""Dense + BM25 retrieval, fused using Reciprocal Rank Fusion (RRF)."""

from src.bm25 import search as bm25_search
from src.config import RRF_K, TOP_K
from src.embeddings import embed_query
from src.vector_store import get_client, search

_client = get_client()


def retrieve_dense(query: str, top_k: int = TOP_K) -> list[dict]:
    """Semantic vector search: robust to paraphrases and natural language."""
    results = search(_client, embed_query(query), top_k=top_k)
    for rank, result in enumerate(results, start=1):
        result["dense_score"] = result["score"]
        result["dense_rank"] = rank
    return results


def retrieve_bm25(query: str, top_k: int = TOP_K) -> list[dict]:
    """Keyword search: valuable for rare terms, IDs, API names, and codes."""
    return bm25_search(query, top_k=top_k)


def reciprocal_rank_fusion(rankings: list[list[dict]], rrf_k: int = RRF_K) -> list[dict]:
    """Fuse orderings without directly combining incompatible score scales."""
    fused: dict[int, dict] = {}
    for ranking in rankings:
        for rank, result in enumerate(ranking, start=1):
            chunk_id = result["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {**result, "rrf_score": 0.0}
            else:
                fused[chunk_id].update(result)
            fused[chunk_id]["rrf_score"] += 1.0 / (rrf_k + rank)

    results = sorted(fused.values(), key=lambda item: item["rrf_score"], reverse=True)
    for rank, result in enumerate(results, start=1):
        result["rrf_rank"] = rank
        result["score"] = result["rrf_score"]
    return results


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Hybrid retrieval: dense candidates + BM25 candidates, fused by RRF."""
    dense = retrieve_dense(query, top_k)
    keyword = retrieve_bm25(query, top_k)
    return reciprocal_rank_fusion([dense, keyword])


def compare_retrieval(query: str, top_k: int = TOP_K) -> dict[str, list[dict]]:
    """Return individual stages so their rankings can be inspected side by side."""
    dense = retrieve_dense(query, top_k)
    bm25 = retrieve_bm25(query, top_k)
    return {"dense": dense, "bm25": bm25,
            "hybrid": reciprocal_rank_fusion([dense, bm25])}
