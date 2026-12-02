"""
vector_store.py — Create, populate, and query a Qdrant vector collection.

Qdrant is a purpose-built vector database.  We use it in **local
file-storage mode** (no server process needed) — it stores data on
disk and loads it when you create a QdrantClient with a path.

Key concepts
------------
- **Collection**: A named group of vectors with a fixed dimensionality
  and distance metric (we use Cosine).
- **Point**: One vector + a JSON payload (we store chunk text and
  metadata there).
- **Payload**: Arbitrary JSON attached to each point.  Qdrant can
  filter on payload fields during search.

Why Qdrant over raw FAISS?
--------------------------
- Built-in payload storage (no separate metadata file).
- Filtering, pagination, and collection management out of the box.
- Easy to swap local mode for a Qdrant server later.
"""

import uuid
from tqdm import tqdm
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
)

from src.config import (
    QDRANT_PATH,
    QDRANT_COLLECTION_NAME,
    EMBEDDING_DIMENSION,
)


def get_client() -> QdrantClient:
    """
    Create a Qdrant client that persists data to disk.

    In local mode, QdrantClient(path=...) opens (or creates) a
    database folder at the given path.  No external Qdrant server
    is required.
    """
    return QdrantClient(path=QDRANT_PATH)


def create_collection(client: QdrantClient,
                      collection_name: str = QDRANT_COLLECTION_NAME,
                      dimension: int = EMBEDDING_DIMENSION) -> None:
    """
    Create a new vector collection (or recreate it if it already exists).

    Parameters
    ----------
    client : QdrantClient
    collection_name : str
    dimension : int
        Must match the embedding model's output dimensionality.
    """
    # recreate_collection drops the old one if it exists, then creates fresh.
    client.recreate_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=dimension,
            distance=Distance.COSINE,
        ),
    )
    print(f"[vector_store] Created collection '{collection_name}' "
          f"(dim={dimension}, distance=cosine)")


def index_chunks(client: QdrantClient,
                 chunks: list[dict],
                 embeddings,
                 collection_name: str = QDRANT_COLLECTION_NAME,
                 batch_size: int = 256) -> None:
    """
    Upload chunks and their embeddings to Qdrant.

    Each chunk becomes a Qdrant "point" with:
        - id:      a UUID (Qdrant requires unique point IDs)
        - vector:  the embedding
        - payload: { chunk_id, doc_id, title, chunk_index, text }

    We upload in batches to avoid memory spikes.
    """
    total = len(chunks)
    print(f"[vector_store] Indexing {total} chunks into '{collection_name}'...")

    for i in tqdm(range(0, total, batch_size), desc="Uploading"):
        batch_chunks = chunks[i : i + batch_size]
        batch_vectors = embeddings[i : i + batch_size]

        points = []
        for chunk, vector in zip(batch_chunks, batch_vectors):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),       # unique point ID
                    vector=vector.tolist(),      # Qdrant expects a list
                    payload={
                        "chunk_id":    chunk["chunk_id"],
                        "doc_id":      chunk["doc_id"],
                        "title":       chunk["title"],
                        "chunk_index": chunk["chunk_index"],
                        "text":        chunk["text"],
                    },
                )
            )

        client.upsert(
            collection_name=collection_name,
            points=points,
        )

    # Verify count
    info = client.get_collection(collection_name)
    print(f"[vector_store] Collection now has {info.points_count} points")


def search(client: QdrantClient,
           query_vector,
           top_k: int = 10,
           collection_name: str = QDRANT_COLLECTION_NAME) -> list[dict]:
    """
    Search the collection for the nearest vectors to *query_vector*.

    Returns
    -------
    list[dict]
        Each dict has: score, chunk_id, doc_id, title, chunk_index, text.
    """
    hits = client.query_points(
        collection_name=collection_name,
        query=query_vector.tolist(),
        limit=top_k,
    ).points

    results = []
    for hit in hits:
        results.append({
            "score":       hit.score,
            "chunk_id":    hit.payload["chunk_id"],
            "doc_id":      hit.payload["doc_id"],
            "title":       hit.payload["title"],
            "chunk_index": hit.payload["chunk_index"],
            "text":        hit.payload["text"],
        })

    return results


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import numpy as np

    client = get_client()
    create_collection(client, dimension=EMBEDDING_DIMENSION)

    # Insert a tiny test batch
    test_chunks = [
        {"chunk_id": 0, "doc_id": "test_001", "title": "test",
         "chunk_index": 0, "text": "This is a test chunk."},
    ]
    test_vectors = np.random.randn(1, EMBEDDING_DIMENSION).astype(np.float32)

    index_chunks(client, test_chunks, test_vectors)

    # Search with a random query
    results = search(client, test_vectors[0], top_k=1)
    print(f"\n  Search returned {len(results)} result(s)")
    if results:
        print(f"  Top hit: score={results[0]['score']:.4f}, "
              f"doc_id={results[0]['doc_id']}")
