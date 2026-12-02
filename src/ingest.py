"""
ingest.py — Load documents from disk and extract text + metadata.

Each Confluence document is a plain-text file whose filename encodes
both the document ID and a human-readable title:

    dsid_<hash>__<title-slug>.txt

This module reads every file, extracts the text, and returns a list
of document dicts with { doc_id, title, text, source_path }.
"""

from pathlib import Path
from typing import Optional

from src.config import DOCS_DIR


def parse_filename(filename: str) -> dict:
    """
    Extract the document ID and a readable title from the filename.

    Example
    -------
    >>> parse_filename("dsid_000aab__operational-onboarding-playbook.txt")
    {'doc_id': 'dsid_000aab', 'title': 'operational-onboarding-playbook'}
    """
    stem = Path(filename).stem                # drop .txt
    parts = stem.split("__", maxsplit=1)      # split on double-underscore

    doc_id = parts[0]
    title = parts[1] if len(parts) > 1 else stem

    return {"doc_id": doc_id, "title": title}


def load_documents(docs_dir: Optional[Path] = None) -> list[dict]:
    """
    Load every .txt file from *docs_dir* and return a list of dicts:

        {
            "doc_id":      "dsid_000aabb424694648b5651aa9a2438c81",
            "title":       "operational-onboarding-and-authorization-playbook-2028",
            "text":        "<full document text>",
            "source_path": "data/raw/confluence/.../dsid_000aab...txt"
        }

    Parameters
    ----------
    docs_dir : Path, optional
        Override the default document directory from config.
    """
    docs_dir = docs_dir or DOCS_DIR

    if not docs_dir.exists():
        raise FileNotFoundError(f"Document directory not found: {docs_dir}")

    documents = []

    for file_path in sorted(docs_dir.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")

        # Skip empty files
        if not text.strip():
            continue

        meta = parse_filename(file_path.name)

        documents.append({
            "doc_id":      meta["doc_id"],
            "title":       meta["title"],
            "text":        text,
            "source_path": str(file_path),
        })

    print(f"[ingest] Loaded {len(documents)} documents from {docs_dir}")
    return documents


# ──────────────────────────────────────────────
# Quick test: run this file directly
# ──────────────────────────────────────────────
if __name__ == "__main__":
    docs = load_documents()
    if docs:
        sample = docs[0]
        print(f"  First doc ID : {sample['doc_id']}")
        print(f"  Title        : {sample['title']}")
        print(f"  Text length  : {len(sample['text'])} chars")
        print(f"  First 200ch  : {sample['text'][:200]}...")