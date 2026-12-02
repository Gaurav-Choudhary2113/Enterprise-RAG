"""
embeddings.py — Generate embeddings for document chunks and queries.

We use the SentenceTransformers library which wraps Hugging Face
models into a simple encode() API.  The model is loaded once and
reused for all calls.

BGE models expect a special instruction prefix when encoding
*queries* (but NOT documents).  This tells the model the text is a
search query so it can produce a retrieval-optimized embedding.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    EMBEDDING_MODEL_NAME,
    EMBEDDING_QUERY_PREFIX,
)

# ── Load the embedding model once ────────────────────────────────
# SentenceTransformer downloads the model on first use and caches it.
# On your RTX 5050 this will use the GPU automatically via PyTorch.
_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str],
                batch_size: int = 64,
                show_progress: bool = True) -> np.ndarray:
    """
    Encode a list of texts into embeddings.

    Parameters
    ----------
    texts : list[str]
        Raw text strings (document chunks).
    batch_size : int
        How many texts to encode per GPU batch.
    show_progress : bool
        Show a tqdm progress bar.

    Returns
    -------
    np.ndarray
        Shape (len(texts), EMBEDDING_DIMENSION), dtype float32.
        Vectors are already L2-normalized by SentenceTransformers
        when the model is configured with normalize_embeddings=True,
        but we normalize explicitly to be safe.
    """
    embeddings = _model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-normalize for cosine similarity
    )

    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single search query.

    For BGE models, we prepend the instruction prefix so the model
    knows this is a retrieval query rather than a document passage.

    Returns
    -------
    np.ndarray
        Shape (EMBEDDING_DIMENSION,), dtype float32, L2-normalized.
    """
    prefixed = EMBEDDING_QUERY_PREFIX + query

    embedding = _model.encode(
        [prefixed],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embedding[0].astype(np.float32)


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    # Test document embedding
    sample_docs = [
        "Redwood uses RBAC for access control.",
        "The onboarding process takes 48 business hours.",
    ]
    doc_emb = embed_texts(sample_docs, show_progress=False)
    print(f"Document embeddings shape: {doc_emb.shape}")
    print(f"L2 norm of first vector  : {np.linalg.norm(doc_emb[0]):.4f}")

    # Test query embedding
    q_emb = embed_query("How does access control work?")
    print(f"Query embedding shape    : {q_emb.shape}")
    print(f"L2 norm                  : {np.linalg.norm(q_emb):.4f}")

    # Cosine similarity (vectors are normalized, so dot product = cosine)
    sims = doc_emb @ q_emb
    print(f"Similarity scores        : {sims}")
