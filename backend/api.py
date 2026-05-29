"""
Clinical Decision Support — FastAPI backend (Phase 1).

Pipeline (matches qa_response_test.ipynb exactly):
  query expansion → hybrid retrieval (BM25+vec, weighted RRF + keyword filter)
  → cross-encoder rerank → Azure OpenAI gpt-5-mini structured answer

Endpoints:
  POST /ask         — full pipeline, returns structured clinical answer
  GET  /health      — liveness + chunk count
  GET  /suggestions — 10 built-in IMCI test questions
"""

import os, re, sqlite3, time, threading, logging
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import sqlite_vec
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import AzureOpenAI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv(Path(__file__).parent.parent / ".env")

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
log = logging.getLogger("cds.api")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
DB_PATH    = str(BASE_DIR / "data" / "rag.db")

EMBED_MODEL  = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

AZURE_API_KEY     = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_ENDPOINT    = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_DEPLOYMENT  = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")

RETRIEVE_N  = 20
RERANK_K    = 5
BM25_WEIGHT = 1.3
VEC_WEIGHT  = 1.0
RRF_K       = 60
MAX_TOKENS  = 2048

# ── Singletons ────────────────────────────────────────────────────────────────
_embedder:  SentenceTransformer | None = None
_reranker:  CrossEncoder | None        = None
_conn:      sqlite3.Connection | None  = None
_az_client: AzureOpenAI | None         = None
_init_lock  = threading.Lock()


def _load_resources():
    global _embedder, _reranker, _conn, _az_client
    if _embedder is not None:
        return
    with _init_lock:
        if _embedder is not None:
            return
        log.info("Loading sentence-transformer embedder …")
        _embedder = SentenceTransformer(EMBED_MODEL)
        log.info("Loading cross-encoder reranker …")
        _reranker = CrossEncoder(RERANK_MODEL)
        log.info("Connecting to RAG database …")
        _conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        _conn.enable_load_extension(True)
        sqlite_vec.load(_conn)
        _conn.enable_load_extension(False)
        log.info("Creating Azure OpenAI client …")
        _az_client = AzureOpenAI(
            api_key=AZURE_API_KEY,
            azure_endpoint=AZURE_ENDPOINT,
            api_version=AZURE_API_VERSION,
        )
        log.info("All resources ready — %d chunks in DB.",
                 _conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])


# ── Query expansion ───────────────────────────────────────────────────────────
_SYNONYMS = {
    "bf": "breastfeeding", "urti": "upper respiratory tract infection",
    "dpt": "DPT", "ors": "oral rehydration salts", "abx": "antibiotic",
    "tb": "tuberculosis", "ari": "acute respiratory infection",
    "lri": "lower respiratory infection", "rr": "respiratory rate",
}

def _expand(q: str) -> str:
    extras = [
        _SYNONYMS[t.lower()]
        for t in re.findall(r"[A-Za-z][A-Za-z\-]*", q)
        if t.lower() in _SYNONYMS and _SYNONYMS[t.lower()].lower() not in q.lower()
    ]
    return q if not extras else f"{q} {' '.join(extras)}"


# ── Hybrid retrieval ──────────────────────────────────────────────────────────
_DRUG_TERMS = [
    "amoxicillin", "ciprofloxacin", "artesunate", "quinine", "paracetamol",
    "vitamin a", "mebendazole", "salbutamol", "ors",
    "plan a", "plan b", "plan c",
    "zinc", "tetracycline", "gentian violet",
]

def _fts_query(q: str) -> str:
    terms = "".join(c if c.isalnum() else " " for c in q).split()
    return " OR ".join(terms) if terms else q

def _required_terms(q: str) -> list[str]:
    known = [r[0] for r in _conn.execute(
        "SELECT DISTINCT classification_name FROM chunks WHERE classification_name IS NOT NULL"
    ).fetchall()]
    ql  = q.lower()
    req = [t for t in _DRUG_TERMS if t in ql]
    req += [c.lower() for c in known if c and c.lower() in ql]
    return req

def _hybrid_search(query: str, n: int = RETRIEVE_N) -> list[dict]:
    qx = _expand(query)
    qv = _embedder.encode([qx], normalize_embeddings=True)[0].astype("float32")

    vec = _conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
        (sqlite_vec.serialize_float32(list(map(float, qv))), n),
    ).fetchall()
    id2cid   = dict(_conn.execute("SELECT id, chunk_id FROM chunks").fetchall())
    vec_rank = {id2cid[r]: i for i, (r, _) in enumerate(vec) if r in id2cid}

    fts = _conn.execute(
        "SELECT chunk_id, bm25(chunks_fts) FROM chunks_fts "
        "WHERE chunks_fts MATCH ? ORDER BY 2 LIMIT ?",
        (_fts_query(qx), n),
    ).fetchall()
    fts_rank = {cid: i for i, (cid, _) in enumerate(fts)}

    fused: dict[str, float] = {}
    for cid, r in vec_rank.items():
        fused[cid] = fused.get(cid, 0.0) + VEC_WEIGHT  / (RRF_K + r)
    for cid, r in fts_rank.items():
        fused[cid] = fused.get(cid, 0.0) + BM25_WEIGHT / (RRF_K + r)

    cids = [c for c, _ in sorted(fused.items(), key=lambda x: -x[1])]
    if not cids:
        return []

    ph   = ",".join("?" * len(cids))
    rows = _conn.execute(
        f"SELECT chunk_id, page_no, page_type, classification_name, severity, display_text "
        f"FROM chunks WHERE chunk_id IN ({ph})", cids,
    ).fetchall()
    by_cid = {r[0]: r for r in rows}

    req     = _required_terms(query)
    results = []
    for cid in cids:
        row = by_cid.get(cid)
        if not row:
            continue
        cid_, pno, ptype, cname, sev, disp = row
        hay = (disp or "").lower() + " " + (cname or "").lower()
        if req and not all(t in hay for t in req):
            continue
        results.append(dict(
            chunk_id=cid_, page=pno, type=ptype,
            classification=cname, severity=sev,
            rrf=round(fused[cid], 4), text=disp,
        ))
    return results


# ── Rerank ────────────────────────────────────────────────────────────────────
def _rerank(query: str, candidates: list[dict], k: int = RERANK_K) -> list[dict]:
    if not candidates:
        return []
    scores = _reranker.predict([(query, c["text"]) for c in candidates])
    for c, s in zip(candidates, scores):
        c["rerank_score"] = float(s)
    return sorted(candidates, key=lambda x: -x["rerank_score"])[:k]


# ── Answer generation ─────────────────────────────────────────────────────────
_SYSTEM_PROMPT = (
    "You are a clinical decision-support assistant grounded STRICTLY in the retrieved IMCI passages.\n"
    "Respond in this exact format:\n\n"
    "CLASSIFICATION: [exact IMCI classification name from passages]\n"
    "KEY SIGNS: [verbatim signs from passage that led to classification]\n"
    "ACTION: [verbatim treatment/referral instruction from passage]\n"
    "CITATION: [p<page>: <classification or section>]\n\n"
    "Rules:\n"
    "1. Every clinical word must be verbatim from the retrieved passages.\n"
    "2. If passages do not support an answer, reply exactly: NOT COVERED — consult a clinician.\n"
    "3. If referral_required=yes or classification contains SEVERE/VERY SEVERE, "
    "start ACTION with: URGENT REFERRAL TO HOSPITAL.\n"
    "4. Do not add text, dosages, or guidance not present in the passages.\n"
    "5. Do not add any text outside the four-field format above."
)

def _format_passages(passages: list[dict]) -> str:
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] p{p['page']} | {p.get('classification') or p.get('type')}")
        lines.append(p["text"])
        lines.append("")
    return "\n".join(lines)

def _parse_answer(text: str) -> dict[str, str]:
    """Extract CLASSIFICATION / KEY SIGNS / ACTION / CITATION from the model output."""
    fields  = ["CLASSIFICATION", "KEY SIGNS", "ACTION", "CITATION"]
    keys    = ["classification", "key_signs", "action", "citation"]
    result  = {k: "" for k in keys}
    pattern = r"(?:^|\n)({}):\s*(.+?)(?=\n(?:{}):|\Z)".format(
        "|".join(fields),
        "|".join(fields),
    )
    for m in re.finditer(pattern, text, re.DOTALL | re.IGNORECASE):
        label = m.group(1).upper().replace(" ", "_")
        value = m.group(2).strip()
        if label == "CLASSIFICATION":
            result["classification"] = value
        elif label == "KEY_SIGNS":
            result["key_signs"] = value
        elif label == "ACTION":
            result["action"] = value
        elif label == "CITATION":
            result["citation"] = value
    return result

def _generate(query: str, passages: list[dict]) -> str:
    user = (
        f"Question: {query}\n\n"
        f"Retrieved passages (cite by [n]):\n{_format_passages(passages)}\n\n"
        f"Answer using ONLY these passages, with verbatim clinical content."
    )
    resp   = _az_client.chat.completions.create(
        model=AZURE_DEPLOYMENT,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user",   "content": user},
        ],
        max_completion_tokens=MAX_TOKENS,
    )
    choice  = resp.choices[0]
    content = choice.message.content
    if not content:
        return f"[EMPTY — finish_reason={choice.finish_reason}]"
    return content.strip()


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_resources()
    yield


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Clinical Decision Support API",
    description="Hybrid RAG + Azure OpenAI clinical Q&A — Phase 1",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Schemas ───────────────────────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)


class Passage(BaseModel):
    page:           int
    classification: str | None
    text:           str
    rerank_score:   float


class AskResponse(BaseModel):
    question:       str
    classification: str
    key_signs:      str
    action:         str
    citation:       str
    raw_answer:     str
    passages:       list[Passage]
    latency_s:      float


# ── Routes ────────────────────────────────────────────────────────────────────
@app.post("/ask", response_model=AskResponse, tags=["inference"])
async def ask(req: AskRequest):
    t0 = time.perf_counter()

    candidates  = _hybrid_search(req.question)
    reranked    = _rerank(req.question, candidates)
    raw_answer  = _generate(req.question, reranked)
    parsed      = _parse_answer(raw_answer)

    return AskResponse(
        question=req.question,
        **parsed,
        raw_answer=raw_answer,
        passages=[
            Passage(
                page=p["page"],
                classification=p.get("classification"),
                text=p["text"],
                rerank_score=p.get("rerank_score", 0.0),
            )
            for p in reranked
        ],
        latency_s=round(time.perf_counter() - t0, 2),
    )


@app.get("/health", tags=["system"])
async def health():
    n = _conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] if _conn else 0
    return {
        "status":     "ok",
        "chunks":     n,
        "deployment": AZURE_DEPLOYMENT,
        "db_path":    DB_PATH,
    }


@app.get("/suggestions", tags=["system"])
async def suggestions():
    return {"questions": [
        "A 9-month-old is calm but has stridor. What is the classification and what should be done?",
        "A 2-year-old has chest indrawing and fast breathing. What antibiotic and for how long?",
        "What is the fast breathing threshold for pneumonia in a 14-month-old?",
        "Child has cough with no chest indrawing and no fast breathing. What is the management?",
        "When should a bronchodilator trial be given before classifying a child with cough?",
        "Child is lethargic, sunken eyes, cannot drink, skin pinch very slow. Classification?",
        "Child is restless, sunken eyes, drinking eagerly. Which dehydration plan applies?",
        "Child has had diarrhoea for 16 days with no signs of dehydration. Treatment?",
        "A child has blood in stool. What antibiotic and for how long?",
        "Child has diarrhoea 2+ weeks and signs of dehydration. Should they be referred?",
    ]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000, reload=True)
