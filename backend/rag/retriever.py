"""
Retriever — given a natural-language query, returns the TOP_K most relevant
document chunks from the LanceDB vector store.
"""
import logging
from typing import Optional

import lancedb

from backend.config import STORE_DIR, TOP_K
from backend.rag.ingest import TABLE_NAME
from backend.rag.embeddings import get_embedder

logger = logging.getLogger(__name__)

_table = None


def _get_table():
    global _table
    if _table is None:
        db = lancedb.connect(str(STORE_DIR))
        if TABLE_NAME not in db.table_names():
            raise RuntimeError(
                f"Vector store table '{TABLE_NAME}' not found. "
                "Run `python -m backend.rag.ingest --source data/raw/` first."
            )
        _table = db.open_table(TABLE_NAME)
    return _table


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Embed the query and return the top_k closest chunks.

    Returns a list of dicts with keys: text, source, chunk_idx, score.
    """
    embedder = get_embedder()
    table    = _get_table()

    query_vec = embedder.encode([query])[0]

    results = (
        table.search(query_vec)
        .metric("cosine")
        .limit(top_k)
        .to_pandas()
    )

    chunks = []
    for _, row in results.iterrows():
        chunks.append({
            "text":      row["text"],
            "source":    row["source"],
            "chunk_idx": int(row["chunk_idx"]),
            "score":     float(row.get("_distance", 0.0)),
        })
    return chunks


def retrieve_texts(query: str, top_k: int = TOP_K) -> list[str]:
    """Convenience wrapper — returns plain text strings only."""
    return [c["text"] for c in retrieve(query, top_k)]
