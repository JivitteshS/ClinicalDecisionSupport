"""
qa_response_test.py — Full RAG + HuggingFace inference pipeline.

Runs 10 IMCI clinical questions through:
  query expansion → hybrid retrieval (BM25 + vector RRF) →
  cross-encoder rerank → HuggingFace InferenceClient answer

The fine-tuned model is served by HF — no weights downloaded locally.

Usage:
  # Set token once (PowerShell):
  #   $env:HF_TOKEN = "hf_..."
  #   $env:HF_REPO  = "jivittesh/llama-3.2-3b-clinical-cds"   (optional override)

  python scripts/qa_response_test.py
  python scripts/qa_response_test.py --repo jivittesh/llama-3.2-3b-clinical-cds
  python scripts/qa_response_test.py --out data/my_results.json
"""

import argparse
import json
import os
import re
import sqlite3
import textwrap
import time
from pathlib import Path

from dotenv import load_dotenv
import numpy as np
import sqlite_vec
from huggingface_hub import HfApi, InferenceClient
from sentence_transformers import CrossEncoder, SentenceTransformer

# ── Paths (relative to project root) ─────────────────────────────────────────
ROOT     = Path(__file__).resolve().parent.parent
DB_PATH  = ROOT / "data" / "rag.db"
OUT_PATH = ROOT / "data" / "qa_response_results.json"

# Load .env from project root (gitignored — safe to store HF_TOKEN there)
load_dotenv(ROOT / ".env", override=True)   # always reload so stale env vars don't linger

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL  = "all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

HF_TOKEN    = os.environ.get("HF_TOKEN",    "")
HF_REPO     = os.environ.get("HF_REPO",     "meta-llama/Llama-3.2-3B-Instruct")
HF_PROVIDER = os.environ.get("HF_PROVIDER", "featherless-ai")

RETRIEVE_N     = 20
RERANK_K       = 5
BM25_WEIGHT    = 1.3
VEC_WEIGHT     = 1.0
RRF_K          = 60
LLM_MAX_TOKENS = 384

# ── Test questions ────────────────────────────────────────────────────────────
QUESTIONS = [
    # page 006 — cough / difficult breathing
    dict(q="A 9-month-old is calm but has stridor. What is the classification and what should be done?",
         exp_page=6, exp_class="SEVERE PNEUMONIA OR VERY SEVERE DISEASE"),
    dict(q="A 2-year-old has chest indrawing and fast breathing. What antibiotic should be given and for how long?",
         exp_page=6, exp_class="PNEUMONIA"),
    dict(q="What is the fast breathing threshold used to classify pneumonia in a 14-month-old?",
         exp_page=6, exp_class=None),
    dict(q="Child has cough with no chest indrawing and no fast breathing. What is the management?",
         exp_page=6, exp_class="COUGH OR COLD"),
    dict(q="When should a rapid-acting bronchodilator trial be given before classifying a child with cough?",
         exp_page=6, exp_class=None),
    # page 007 — diarrhoea / dehydration
    dict(q="A child is lethargic, has sunken eyes, cannot drink, skin pinch goes back very slowly. What classification?",
         exp_page=7, exp_class="SEVERE DEHYDRATION"),
    dict(q="Child is restless and irritable, has sunken eyes, and is drinking eagerly. Which dehydration plan applies?",
         exp_page=7, exp_class="SOME DEHYDRATION"),
    dict(q="Child has had diarrhoea for 16 days with no signs of dehydration. What is the treatment?",
         exp_page=7, exp_class="PERSISTENT DIARRHOEA"),
    dict(q="A child has blood in their stool. What antibiotic should be given and for how long?",
         exp_page=7, exp_class="DYSENTERY"),
    dict(q="Child has diarrhoea for more than 2 weeks and shows signs of dehydration. Should they be referred?",
         exp_page=7, exp_class="SEVERE PERSISTENT DIARRHOEA"),
]

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a clinical decision-support assistant grounded STRICTLY in the retrieved IMCI passages.\n"
    "Rules you MUST follow:\n"
    "1. Quote clinical specifics (drugs, doses, plan names, follow-up days, referral) VERBATIM from the passages.\n"
    "2. If the passages do not support an answer, reply exactly: "
    "\"The IMCI guidelines do not cover this; consult a clinician.\"\n"
    "3. Cite the source for every clinical fact as [p<page>: <classification or section>].\n"
    "4. If a SEVERE/VERY SEVERE classification applies or referral_required=yes, "
    "state the urgent referral instruction prominently.\n"
    "5. Be concise. Do not invent dosages, ages, drugs or guidance not in the passages."
)

# ── Medical synonym expansion ─────────────────────────────────────────────────
SYNONYMS = {
    "bf":   "breastfeeding",
    "urti": "upper respiratory tract infection",
    "dpt":  "DPT",
    "ors":  "oral rehydration salts",
    "abx":  "antibiotic",
    "tb":   "tuberculosis",
    "ari":  "acute respiratory infection",
    "lri":  "lower respiratory infection",
    "rr":   "respiratory rate",
}

KNOWN_DRUG_TERMS = [
    "amoxicillin", "ciprofloxacin", "artesunate", "quinine", "paracetamol",
    "vitamin a", "mebendazole", "salbutamol", "ors",
    "plan a", "plan b", "plan c",
    "zinc", "tetracycline", "gentian violet",
]


def expand_query(q: str) -> str:
    toks   = re.findall(r"[A-Za-z][A-Za-z\-]*", q)
    extras = [SYNONYMS[t.lower()] for t in toks
              if t.lower() in SYNONYMS and SYNONYMS[t.lower()].lower() not in q.lower()]
    return q if not extras else (q + " " + " ".join(extras))


# ── DB + embedder setup ───────────────────────────────────────────────────────
def build_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def build_embedder():
    return SentenceTransformer(EMBED_MODEL)


def embed(embedder, texts):
    return embedder.encode(list(texts), normalize_embeddings=True,
                           show_progress_bar=False).astype("float32")


# ── Hybrid retrieval ──────────────────────────────────────────────────────────
def _fts_query(q: str) -> str:
    terms = "".join(ch if ch.isalnum() else " " for ch in q).split()
    return " OR ".join(terms) if terms else q


def _required_terms(q: str, known_classes: list[str]) -> list[str]:
    ql  = q.lower()
    req = [t for t in KNOWN_DRUG_TERMS if t in ql]
    req += [cls.lower() for cls in known_classes if cls and cls.lower() in ql]
    return req


def hybrid_search(query: str, conn, embedder, known_classes: list[str],
                  n: int = RETRIEVE_N) -> list[dict]:
    qx = expand_query(query)
    qv = embed(embedder, [qx])[0]

    vec = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
        (sqlite_vec.serialize_float32(list(map(float, qv))), n)
    ).fetchall()
    id2cid   = dict(conn.execute("SELECT id, chunk_id FROM chunks").fetchall())
    vec_rank = {id2cid[r]: i for i, (r, _) in enumerate(vec) if r in id2cid}

    fts = conn.execute(
        "SELECT chunk_id, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? "
        "ORDER BY 2 LIMIT ?", (_fts_query(qx), n)
    ).fetchall()
    fts_rank = {cid: i for i, (cid, _) in enumerate(fts)}

    fused: dict[str, float] = {}
    for cid, r in vec_rank.items():
        fused[cid] = fused.get(cid, 0.0) + VEC_WEIGHT  / (RRF_K + r)
    for cid, r in fts_rank.items():
        fused[cid] = fused.get(cid, 0.0) + BM25_WEIGHT / (RRF_K + r)

    cids = [cid for cid, _ in sorted(fused.items(), key=lambda x: -x[1])]
    if not cids:
        return []

    placeholders = ",".join("?" * len(cids))
    rows = conn.execute(
        f"SELECT chunk_id, page_no, page_type, classification_name, severity, "
        f"display_text FROM chunks WHERE chunk_id IN ({placeholders})", cids
    ).fetchall()
    by_cid = {r[0]: r for r in rows}

    req     = _required_terms(query, known_classes)
    results = []
    for cid in cids:
        row = by_cid.get(cid)
        if not row:
            continue
        cid_, pno, ptype, cname, sev, disp = row
        hay = (disp or "").lower() + " " + (cname or "").lower()
        if req and not all(term in hay for term in req):
            continue
        results.append(dict(
            chunk_id=cid_, page=pno, type=ptype, classification=cname,
            severity=sev, rrf=round(fused[cid], 4),
            in_vec=cid in vec_rank, in_bm25=cid in fts_rank,
            text=disp,
        ))
    return results


# ── Cross-encoder rerank ──────────────────────────────────────────────────────
def rerank(query: str, candidates: list[dict], reranker: CrossEncoder,
           k: int = RERANK_K) -> list[dict]:
    if not candidates:
        return []
    scores = reranker.predict([(query, c["text"]) for c in candidates])
    for c, s in zip(candidates, scores):
        c["rerank"] = float(s)
    return sorted(candidates, key=lambda x: -x["rerank"])[:k]


# ── HuggingFace answer generation ─────────────────────────────────────────────
def _format_passages(passages: list[dict]) -> str:
    lines = []
    for i, p in enumerate(passages, 1):
        lines.append(f"[{i}] p{p['page']} | {p.get('classification') or p.get('type')}")
        lines.append(p["text"])
        lines.append("")
    return "\n".join(lines)


def _build_llama3_prompt(system: str, user: str) -> str:
    """
    Manually format the Llama 3.2 chat prompt.

    Bypasses chat_template entirely — fixes the HF Inference API error:
      'As of transformers v4.44, default chat template is no longer allowed'
    which fires when push_to_hub_merged doesn't preserve the tokenizer chat_template.
    """
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}"
        "<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}"
        "<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def answer(query: str, passages: list[dict], client: InferenceClient) -> str:
    """Call the fine-tuned model on HF Hub via text_generation. No local weights."""
    user   = (f"Question: {query}\n\n"
              f"Retrieved passages (cite by [n]):\n{_format_passages(passages)}\n\n"
              f"Answer using ONLY these passages, with verbatim clinical content and citations.")
    prompt = _build_llama3_prompt(SYSTEM_PROMPT, user)
    result = client.text_generation(
        prompt,
        max_new_tokens = LLM_MAX_TOKENS,
        temperature    = 0.0,
        do_sample      = False,
        stop_sequences = ["<|eot_id|>", "<|end_of_text|>"],
    )
    return result.strip()


# ── Full pipeline per query ───────────────────────────────────────────────────
def qa(query: str, conn, embedder, reranker, client, known_classes) -> dict:
    t0       = time.time()
    cands    = hybrid_search(query, conn, embedder, known_classes, n=RETRIEVE_N)
    reranked = rerank(query, cands, reranker, k=RERANK_K)
    ans      = answer(query, reranked, client)
    return {
        "query":    query,
        "expanded": expand_query(query),
        "passages": reranked,
        "answer":   ans,
        "latency_s": round(time.time() - t0, 2),
    }


def _is_hit(passages: list[dict], exp_page: int, exp_class: str | None) -> bool:
    for r in passages:
        if r["page"] != exp_page:
            continue
        if exp_class is None:
            return True
        if (r.get("classification") or "").upper() == exp_class.upper():
            return True
    return False


# ── Entry point ───────────────────────────────────────────────────────────────
def main(hf_repo: str, out_path: Path) -> None:
    # ── Validate token ────────────────────────────────────────────────────────
    if not HF_TOKEN:
        raise SystemExit(
            "ERROR: HF_TOKEN not set.\n"
            "  PowerShell:  $env:HF_TOKEN = 'hf_...'\n"
            "  bash:        export HF_TOKEN=hf_..."
        )

    # ── Verify model exists on HF Hub ────────────────────────────────────────
    print(f"Checking model: {hf_repo} via {HF_PROVIDER}")
    try:
        info = HfApi(token=HF_TOKEN).model_info(hf_repo)
        print(f"  Found  : {info.modelId}")
        print(f"  Updated: {info.lastModified}")
    except Exception as e:
        print(f"  model_info note: {e} — continuing anyway")

    client = InferenceClient(model=hf_repo, provider=HF_PROVIDER, token=HF_TOKEN)

    # ── Warm up inference container ───────────────────────────────────────────
    print("\nWarming up HF inference container (first request may take 20-60s)...")
    t0 = time.time()
    try:
        client.text_generation(
            _build_llama3_prompt("You are a helpful assistant.", "hi"),
            max_new_tokens=1, temperature=0.0, do_sample=False,
        )
        print(f"  Container ready in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"  Warm-up warning: {e} — continuing anyway")

    # ── Load local components (DB, embedder, reranker) ────────────────────────
    print(f"\nConnecting to DB: {DB_PATH}")
    conn = build_db(DB_PATH)
    n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"  {n_chunks} chunks loaded")

    known_classes = [r[0] for r in conn.execute(
        "SELECT DISTINCT classification_name FROM chunks "
        "WHERE classification_name IS NOT NULL"
    ).fetchall()]

    print(f"Loading embedder  : {EMBED_MODEL}")
    embedder = build_embedder()

    print(f"Loading reranker  : {RERANK_MODEL}")
    reranker = CrossEncoder(RERANK_MODEL)

    # ── Run all questions ─────────────────────────────────────────────────────
    print(f"\nRunning {len(QUESTIONS)} questions through pipeline...\n" + "─" * 72)
    results = []
    for i, item in enumerate(QUESTIONS, 1):
        print(f"Q{i}/{len(QUESTIONS)}: {item['q'][:70]}...")
        r   = qa(item["q"], conn, embedder, reranker, client, known_classes)
        hit = _is_hit(r["passages"], item["exp_page"], item["exp_class"])
        top = r["passages"][0] if r["passages"] else {}
        results.append(dict(
            qid           = i,
            question      = item["q"],
            expected_page = item["exp_page"],
            expected_class= item["exp_class"],
            top_page      = top.get("page"),
            top_class     = top.get("classification"),
            top_rerank    = round(top.get("rerank", 0.0), 3) if top else None,
            hit           = hit,
            latency_s     = r["latency_s"],
            answer        = r["answer"],
        ))
        print(f"  {'HIT ✓' if hit else 'MISS ✗'}  ({r['latency_s']}s)")

    # ── Summary ───────────────────────────────────────────────────────────────
    hits = sum(1 for r in results if r["hit"])
    print(f"\n{'─' * 72}")
    print(f"Retrieval hit-rate (top-{RERANK_K}): {hits}/{len(QUESTIONS)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Results saved → {out_path}")

    # ── Per-question answers ──────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print(" PER-QUESTION ANSWERS")
    print("=" * 80)
    for r in results:
        print(f"\nQ{r['qid']} [{'HIT' if r['hit'] else 'MISS'}]  ({r['latency_s']}s)")
        print(f"  Q  : {r['question']}")
        print(f"  Exp: p{r['expected_page']} {r['expected_class'] or '(any)'}"
              f"   Top: p{r['top_page']} {r['top_class']}  rerank={r['top_rerank']}")
        print("  A  :")
        for ln in textwrap.wrap(r["answer"] or "", 86):
            print("       " + ln)

    conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QA pipeline with HF remote inference")
    parser.add_argument("--repo", default=HF_REPO,
                        help=f"HuggingFace repo id (default: {HF_REPO})")
    parser.add_argument("--out",  default=str(OUT_PATH),
                        help=f"Output JSON path (default: {OUT_PATH})")
    args = parser.parse_args()
    main(hf_repo=args.repo, out_path=Path(args.out))
