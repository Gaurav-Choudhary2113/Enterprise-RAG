"""Cross-encoder reranking of the hybrid-retrieval candidate shortlist."""

from sentence_transformers import CrossEncoder

from src.config import CROSS_ENCODER_MODEL_NAME

_model = None


def _get_model() -> CrossEncoder:
    """Load the model only when reranking is invoked, then reuse it."""
    global _model
    if _model is None:
        _model = CrossEncoder(CROSS_ENCODER_MODEL_NAME)
    return _model


def rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    """Score ``(query, chunk)`` pairs jointly and keep the best passages.

    Unlike an embedding model, a cross-encoder can attend to every token of
    both texts together. That gives stronger relevance ordering but costs more,
    which is why it runs only after retrieval has narrowed the candidate set.
    """
    if not results or top_k <= 0:
        return []

    scores = _get_model().predict([(query, result["text"]) for result in results])
    reranked = [{**result, "rerank_score": float(score)}
                for result, score in zip(results, scores)]
    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    for rank, result in enumerate(reranked, start=1):
        result["rerank_rank"] = rank
        result["score"] = result["rerank_score"]
    return reranked[:top_k]
