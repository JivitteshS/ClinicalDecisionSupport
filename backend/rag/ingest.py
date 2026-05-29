"""
Document ingestion pipeline.

Usage:
    python -m backend.rag.ingest --source data/raw/who_essential_medicines.pdf
    python -m backend.rag.ingest --source data/raw/  # ingest whole directory

Supported formats: PDF, plain text (.txt), Markdown (.md)
"""
import argparse
import logging
from pathlib import Path

import lancedb
import pypdf
import pyarrow as pa

from backend.config import STORE_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from backend.rag.embeddings import get_embedder

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

TABLE_NAME = "medical_docs"


# ── Text extraction ─────────────────────────────────────────────────────────────

def extract_text_pdf(path: Path) -> str:
    reader = pypdf.PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def extract_text_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_text_pdf(path)
    if suffix in {".txt", ".md"}:
        return extract_text_txt(path)
    raise ValueError(f"Unsupported file type: {suffix}")


# ── Chunking ────────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Split text into overlapping character-based chunks.
    chunk_size and overlap are in characters (approx 4 chars ≈ 1 token).
    """
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ── Vector store ────────────────────────────────────────────────────────────────

def get_or_create_table(db: lancedb.DBConnection, dim: int):
    schema = pa.schema([
        pa.field("id",        pa.utf8()),
        pa.field("source",    pa.utf8()),
        pa.field("chunk_idx", pa.int32()),
        pa.field("text",      pa.utf8()),
        pa.field("vector",    pa.list_(pa.float32(), dim)),
    ])
    if TABLE_NAME in db.table_names():
        return db.open_table(TABLE_NAME)
    return db.create_table(TABLE_NAME, schema=schema)


def ingest_file(path: Path, embedder, table) -> int:
    logger.info("Ingesting %s", path.name)
    text   = extract_text(path)
    chunks = chunk_text(text)
    embeddings = embedder.encode(chunks)

    rows = [
        {
            "id":        f"{path.stem}_{i}",
            "source":    path.name,
            "chunk_idx": i,
            "text":      chunk,
            "vector":    emb,
        }
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]
    table.add(rows)
    logger.info("  → %d chunks added", len(rows))
    return len(rows)


def ingest(source: str) -> None:
    source_path = Path(source)
    paths: list[Path] = []

    if source_path.is_dir():
        for ext in ("*.pdf", "*.txt", "*.md"):
            paths.extend(source_path.glob(ext))
    elif source_path.is_file():
        paths = [source_path]
    else:
        raise FileNotFoundError(f"Source not found: {source}")

    if not paths:
        logger.warning("No supported files found in %s", source)
        return

    embedder = get_embedder()
    dim      = embedder.dimension

    STORE_DIR.mkdir(parents=True, exist_ok=True)
    db    = lancedb.connect(str(STORE_DIR))
    table = get_or_create_table(db, dim)

    total = 0
    for p in paths:
        total += ingest_file(p, embedder, table)

    logger.info("Ingestion complete. Total chunks: %d", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest medical documents into LanceDB")
    parser.add_argument("--source", required=True, help="PDF/TXT file or directory")
    args = parser.parse_args()
    ingest(args.source)
