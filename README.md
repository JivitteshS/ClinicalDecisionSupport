# Clinical Decision Support

A retrieval-augmented question-answering system for WHO IMCI (Integrated
Management of Childhood Illness) protocols, designed for healthcare
workers in low-resource settings.

A nurse or paramedic can ask, *"Child with chest indrawing and fast
breathing — classification and antibiotic?"* and receive a grounded,
verbatim, citation-backed clinical answer derived from the IMCI chart
booklet.


---

## Current status

| Component | Status | What's used  |
|---|---|---|
| PDF extraction (per-page, type-aware) | Working | Azure OpenAI GPT-5-mini (vision) + PyMuPDF |
| Structured chunking + RAG store | Working | SQLite + `sqlite-vec` + FTS5 |
| Hybrid retrieval (BM25 + vector, weighted RRF) | Working | `all-MiniLM-L6-v2` |
| Cross-encoder rerank | Working | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Answer generation | Working | Azure OpenAI GPT-5-mini, structured output |
| FastAPI backend | Working | `backend/api.py` (`/ask`, `/health`, `/suggestions`) |
| Streamlit frontend | Tested on Windows UI | `frontend/app.py` |
| On-device LLM (Llama 3.2 3B GGUF) | Scaffolded, not active | `backend/main.py` + `backend/inference/` |
| React Native mobile app | Scaffolded, not tested | `mobile/` |
| Fine-tuning pipeline | Scaffolded | `finetune/` |

---

## Phase 1 pipeline (what runs today)

```
question
   │
   ▼
[ query expansion: medical abbreviation synonyms ]
   │
   ▼
[ hybrid retrieval ]
     BM25 (FTS5)  ┐
                  ├─►  weighted RRF fusion ──► keyword/drug filter
     vector KNN ──┘     (BM25_WEIGHT=1.3, VEC_WEIGHT=1.0)
   │
   ▼
[ cross-encoder rerank → top 5 passages ]
   │
   ▼
[ Azure OpenAI GPT-5-mini ]
     system prompt forces verbatim, four-field output:
     CLASSIFICATION / KEY SIGNS / ACTION / CITATION
   │
   ▼
JSON response (parsed fields + raw + retrieved passages + latency)
```

Key safety rules baked into the prompt:
- Every clinical word must be verbatim from the retrieved passages.
- Fallback: `NOT COVERED — consult a clinician`.
- If `severity ∈ {SEVERE, VERY SEVERE}` or `referral_required = yes`,
  the `ACTION` field is prefixed with `URGENT REFERRAL TO HOSPITAL`.

---

## Design decisions

A short summary; the full set is in [`ARCHITECTURE_DECISIONS.md`](ARCHITECTURE_DECISIONS.md)
and the notebook subsystem README at [`notebooks/README.md`](notebooks/README.md).

- **Page-type-aware extraction.** Each PDF page is first classified
  (`graph`, `table`, `text`, `table_of_contents`, `other`) then routed
  to a type-specific schema. A single universal prompt loses row/column
  and decision-flow bindings on dense clinical pages.
- **Per-classification chunking, not per-page.** A page with three
  severity branches becomes three retrievable chunks, each a complete
  self-contained decision (signs → classification → treatment).
- **Embed-lean / return-rich.** What we embed (a lean discriminative
  string) is not what we return (the rich verbatim passage + structured
  JSON payload). Lean strings keep sibling branches separable in vector
  space; rich payloads preserve verbatim doses and an audit trail.
- **Hybrid search with BM25 over-weighted (1.3 vs 1.0).** Pure dense
  search blurs drug names; for clinical use that is a safety issue, so
  exact-term recall is weighted higher than semantic similarity.
- **Cross-encoder rerank.** A lightweight `ms-marco-MiniLM-L-6-v2`
  rerank over the fused top-N catches cases where RRF order is close.
- **Required-term filter.** If the query mentions a drug or a
  classification name, candidates that do not contain that term are
  dropped before reranking — prevents near-miss substitutions.
- **SQLite + sqlite-vec + FTS5 as the store.** Embedded, on-device
  portable. Same code will ship inside a mobile app in Phase 2 with
  no rewrite. Not a cloud vector DB — would break the eventual
  offline goal.
- **Verbatim text throughout.** No paraphrasing of treatments, doses,
  or classifications, anywhere in the pipeline.
- **Structured JSON is the single source of truth.** Lean strings,
  display text, and metadata are deterministic projections of the
  JSON, so they cannot drift from the source.

---

## Repository layout

```
ClinicalDecisionSupport/
├── backend/
│   ├── api.py                       # Phase 1 backend (working) — Azure GPT-5-mini + hybrid retrieval + rerank
│   ├── main.py                      # Phase 2 scaffold — LanceDB + llama-cpp (not active)
│   ├── config.py                    # Phase 2 config defaults
│   ├── inference/model.py           # Phase 2 llama-cpp wrapper (not active)
│   ├── rag/{ingest,retriever,embeddings}.py   # Phase 2 LanceDB pipeline (not active)
│   └── requirements.txt
│
├── frontend/
│   └── app.py                       # Streamlit UI (current frontend, mobile-styled)
│
├── notebooks/
│   ├── README.md                    # Subsystem README for extraction + retrieval pipeline
│   ├── pdf_extraction_experiment.ipynb   # PDF -> per-page structured JSON (5-type classifier + 4 schemas)
│   ├── rag_retrieval_test.ipynb     # Build SQLite RAG store + hybrid retrieval test
│   ├── rag_store.ipynb              # Flexible single-table SQLite store experiments
│   ├── chunking_experiments.ipynb   # Chunking strategy A/B experiments
│   ├── chunking_eval.ipynb          # Recall@k + answer correctness evaluation
│   ├── qa_response_test.ipynb       # Reference full-pipeline notebook (backend/api.py mirrors this)
│   └── run_rag_eval.py              # Script form of RAG evaluation
│
├── scripts/
│   ├── run_full_extraction.py       # Batch extraction over the full booklet
│   ├── download_docs.py             # Pulls WHO source PDFs
│   ├── qa_response_test.py          # Script form of qa_response_test.ipynb
│   ├── test_hf_inference.py         # Quick HF inference smoke test
│   ├── setup.sh / download_model.sh / ingest_sample_data.sh   # Phase 2 setup helpers
│   └── start_backend.bat            # Phase 2 launcher (expects local GGUF — not active)
│
├── mobile/                          # React Native scaffold (Phase 2, not yet tested)
│
├── finetune/                        # Fine-tuning scaffold (Phase 2)
│
├── eval/                            # Evaluation harness + test questions
│
├── docs/                            # Architecture + timeline docs
│
├── data/
│   ├── raw/                         # Source PDFs (gitignored)
│   ├── all_extracted/               # Per-page structured JSON + rendered passages
│   ├── page_classification.json     # 80-page page-type catalogue
│   ├── rag.db                       # SQLite store (chunks + vec_chunks + chunks_fts)
│   └── xref_index.json              # Title -> page index from TOC pages
│
├── ARCHITECTURE_DECISIONS.md
├── EVALUATION_DATASET_GUIDE.md
└── README.md                        # this file
```

---

## Quick start (Phase 1 — what works today)

### 1. Environment
```bash
python -m venv clinical-support
.\clinical-support\Scripts\activate      # Windows
# source clinical-support/bin/activate    # Linux/Mac

pip install -r backend/requirements.txt
pip install openai pymupdf pillow sentence-transformers sqlite-vec numpy \
            python-dotenv fastapi uvicorn pydantic streamlit requests
```

### 2. Credentials
Copy `.env.example` to `.env` at the repo root and fill in:
```
AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2025-01-01-preview
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
```
`.env` is gitignored — do not commit credentials.

### 3. Build the RAG store
The pipeline expects `data/rag.db` populated with chunks. Either:

- Re-build from the extracted JSON via `notebooks/rag_retrieval_test.ipynb`
  (set `PAGES` to the pages you want, run Sections 1–5), or
- Run the bulk extraction first via `scripts/run_full_extraction.py` (uses
  `os.getenv` for credentials), then ingest via the notebook.

The store the backend reads is at `data/rag.db`.

### 4. Run the backend
```bash
python -m backend.api
# or
uvicorn backend.api:app --reload --host 0.0.0.0 --port 8000
```
The lifespan handler loads the embedder, the cross-encoder reranker,
the SQLite/sqlite-vec connection, and the Azure client once. Docs at
`http://localhost:8000/docs`.

### 5. Run the frontend
```bash
streamlit run frontend/app.py
```
Defaults to `http://localhost:8000` for the backend. The Streamlit UI is
styled as a narrow centered column to mimic a phone screen; tested on
the Windows desktop.

### 6. Ask a question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Child has chest indrawing and fast breathing. What antibiotic and for how long?"}'
```

---

## Data extraction & retrieval pipeline

The notebook subsystem that builds the RAG store from the IMCI PDF
(page classification, type-specific structured extraction, chunking,
embedding, indexing) is documented separately in
[`notebooks/README.md`](notebooks/README.md).

That subsystem produces `data/all_extracted/page_NNN.json|.md` (structured
extraction = source of truth) and `data/rag.db` (the SQLite + sqlite-vec
+ FTS5 store the backend reads).

---

## Other documentation

- [`ARCHITECTURE_DECISIONS.md`](ARCHITECTURE_DECISIONS.md) — design
  decisions in long form (storage, hybrid search, embed-lean / return-rich,
  on-device target).
- [`EVALUATION_DATASET_GUIDE.md`](EVALUATION_DATASET_GUIDE.md) — how the
  evaluation set is built and used.
- [`docs/architecture.md`](docs/architecture.md) — system diagram.
- [`docs/week-by-week-timeline.md`](docs/week-by-week-timeline.md) —
  delivery timeline.

---

## Roadmap (Phase 2 —  not yet active)

- **On-device LLM.** Replace the Azure call with `llama-cpp-python` over
  a quantised Llama 3.2 3B (Q4_K_M) loaded from `models/`. The scaffold
  lives in `backend/inference/model.py`; `backend/main.py` exposes a
  `/query` endpoint that uses it. The current blocker is the GGUF download
  (`scripts/download_model.sh`) and a model swap in the FastAPI app.
- **Mobile app.** Package the same SQLite + sqlite-vec store and an
  on-device embedding model alongside the LLM in a React Native shell
  (`mobile/`). UI mirrors the Streamlit layout we have today.
- **Fine-tuning.** `finetune/` scaffolds Unsloth + QLoRA training on
  combined `MedMCQA / MedQA / PubMedQA`. The on-device model would be
  the fine-tuned GGUF rather than the base Llama.
- **More source documents.** Add additional WHO guidelines beyond IMCI;
  the page-type classifier + per-type extractors already generalise
  in principle.

---

## Safety notice

This is a clinical decision **support** tool. The pipeline preserves
verbatim treatment text, doses, footnote caveats, and citations from
the source guideline — and the backend's system prompt requires the
LLM to use only that retrieved verbatim content — but the system does
not replace clinical judgement and is not approved for diagnostic use.
Critical decisions must be verified by a qualified clinician.
