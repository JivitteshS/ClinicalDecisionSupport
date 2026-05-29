"""
FastAPI application — Clinical Decision Support backend.

Endpoints:
  POST /query     — RAG-augmented generation
  POST /query/raw — Direct generation (no RAG)
  GET  /health    — Liveness probe
  GET  /sources   — List ingested document sources
"""
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import lancedb

from backend.config import CORS_ORIGINS, STORE_DIR, API_HOST, API_PORT
from backend.inference.model import llm
from backend.rag.retriever import retrieve, retrieve_texts
from backend.rag.ingest import TABLE_NAME

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Lifespan ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    llm.load()
    yield
    # cleanup (nothing needed for llama.cpp)


# ── App ─────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Clinical Decision Support API",
    description="Offline-capable RAG + LLM API for healthcare workers.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ─────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int    = Field(4, ge=1, le=10)
    max_tokens: int = Field(512, ge=64, le=2048)


class SourceChunk(BaseModel):
    text:      str
    source:    str
    chunk_idx: int
    score:     float


class QueryResponse(BaseModel):
    answer:      str
    sources:     list[SourceChunk]
    latency_ms:  float


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    store_ready:  bool


# ── Routes ──────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    store_ready = False
    try:
        db = lancedb.connect(str(STORE_DIR))
        store_ready = TABLE_NAME in db.table_names()
    except Exception:
        pass

    return HealthResponse(
        status="ok",
        model_loaded=llm._initialised,
        store_ready=store_ready,
    )


@app.get("/sources", tags=["system"])
async def list_sources():
    """Return the distinct document sources in the vector store."""
    try:
        db    = lancedb.connect(str(STORE_DIR))
        table = db.open_table(TABLE_NAME)
        df    = table.to_pandas()[["source"]].drop_duplicates()
        return {"sources": df["source"].tolist()}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/query", response_model=QueryResponse, tags=["inference"])
async def query_with_rag(req: QueryRequest):
    """Retrieve relevant chunks, then generate an answer."""
    t0 = time.perf_counter()

    try:
        chunks = retrieve(req.question, top_k=req.top_k)
    except RuntimeError as exc:
        # Vector store not yet populated — fall back to direct generation
        logger.warning("RAG unavailable (%s); falling back to direct generation.", exc)
        chunks = []

    context_texts = [c["text"] for c in chunks]

    answer = llm.generate(
        user_query=req.question,
        context_chunks=context_texts if context_texts else None,
        max_tokens=req.max_tokens,
    )

    latency_ms = (time.perf_counter() - t0) * 1000

    return QueryResponse(
        answer=answer,
        sources=[SourceChunk(**c) for c in chunks],
        latency_ms=round(latency_ms, 1),
    )


@app.post("/query/raw", tags=["inference"])
async def query_raw(req: QueryRequest):
    """Direct generation without RAG (useful for comparison / testing)."""
    t0     = time.perf_counter()
    answer = llm.generate(user_query=req.question, max_tokens=req.max_tokens)
    return {
        "answer":     answer,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


# ── Entry point ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host=API_HOST, port=API_PORT, reload=False)
