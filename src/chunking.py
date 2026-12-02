"""
chunking.py — Split documents into overlapping, token-aware chunks.

Why token-based chunking?
-------------------------
Embedding models and LLMs work with *tokens*, not characters.
A chunk of 512 tokens consistently fills the same amount of model
context regardless of whether the text uses short or long words.

We use the `transformers` tokenizer that matches our embedding model
so the token count is exact.  The chunking logic is:

    1. Tokenize the full document text.
    2. Slide a window of CHUNK_SIZE tokens with CHUNK_OVERLAP overlap.
    3. Decode each window back to text.
    4. Attach doc_id, title, and chunk index as metadata.
"""

from transformers import AutoTokenizer

from src.config import (
    EMBEDDING_MODEL_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# ── Load the tokenizer once at module level ──────────────────────
# AutoTokenizer downloads the tokenizer files on first use and caches
# them locally.  It converts text → token IDs and back.
_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)


def chunk_document(doc: dict,
                   chunk_size: int = CHUNK_SIZE,
                   chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Split a single document into overlapping token-based chunks.

    Parameters
    ----------
    doc : dict
        Must contain keys: doc_id, title, text.
    chunk_size : int
        Maximum number of tokens per chunk.
    chunk_overlap : int
        Number of tokens shared between consecutive chunks.

    Returns
    -------
    list[dict]
        Each dict has: chunk_id, doc_id, title, chunk_index, text.
    """
    text = doc["text"]

    # Tokenize without special tokens ([CLS], [SEP]) —
    # we only want the content tokens for splitting.
    token_ids = _tokenizer.encode(text, add_special_tokens=False)

    chunks = []
    start = 0
    step = chunk_size - chunk_overlap  # how far the window advances

    while start < len(token_ids):
        end = start + chunk_size
        window = token_ids[start:end]

        # Decode token IDs back into readable text.
        # skip_special_tokens drops any stray special tokens;
        # clean_up_tokenization_spaces merges subword artifacts.
        chunk_text = _tokenizer.decode(
            window,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        chunks.append({
            "doc_id":      doc["doc_id"],
            "title":       doc["title"],
            "chunk_index": len(chunks),
            "text":        chunk_text,
        })

        start += step

    return chunks


def chunk_all_documents(documents: list[dict],
                        chunk_size: int = CHUNK_SIZE,
                        chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Chunk a list of documents and assign globally unique chunk_ids.

    Returns a flat list of chunk dicts, each with:
        chunk_id, doc_id, title, chunk_index, text
    """
    all_chunks = []

    for doc in documents:
        doc_chunks = chunk_document(doc, chunk_size, chunk_overlap)
        for chunk in doc_chunks:
            chunk["chunk_id"] = len(all_chunks)  # global sequential ID
            all_chunks.append(chunk)

    print(f"[chunking] Created {len(all_chunks)} chunks "
          f"from {len(documents)} documents "
          f"(size={chunk_size}, overlap={chunk_overlap})")

    return all_chunks


# ──────────────────────────────────────────────
# Quick test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    from src.ingest import load_documents

    docs = load_documents()
    chunks = chunk_all_documents(docs[:5])  # test with first 5 docs

    print(f"\n  Sample chunk:")
    sample = chunks[0]
    for key in ("chunk_id", "doc_id", "title", "chunk_index"):
        print(f"    {key}: {sample[key]}")
    print(f"    text (first 200 chars): {sample['text'][:200]}...")
