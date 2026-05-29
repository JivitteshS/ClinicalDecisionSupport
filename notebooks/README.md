# Extraction & Retrieval Pipeline — IMCI Clinical Knowledge

Turns the WHO IMCI chart booklet (a visual PDF of decision flowcharts,
dosing tables, and counselling text) into a structured, hybrid-searchable
knowledge base for the Clinical Decision Support app.

This README documents the **notebook tooling in this folder** — the data
extraction and RAG retrieval layer. For the broader project (backend,
frontend, fine-tuning roadmap, mobile target), see the top-level
[`README`](../README.md).

---

## Current implementation status

| Component | Status | Stack |
|---|---|---|
| PDF page rendering | Working | PyMuPDF |
| Page classification (5-type) | Working | Azure OpenAI **GPT-5-mini** (vision) |
| Structured extraction (graph / table / outlier / text) | Working | Type-specific schemas + 2-call extract / validate / repair |
| Chunking & hybrid retrieval | Working | SQLite + sqlite-vec + FTS5, `all-MiniLM-L6-v2` embeddings, RRF fusion |
| Answer generation (frontend) | Working — tested on **Windows UI only** | Azure OpenAI **GPT-5-mini** |
| Mobile app | **Not yet tested** | Planned |
| On-device LLM (Llama 3.2 3B Q4) | **Not yet implemented** | Planned for mobile port |

Today's generation path is GPT-5-mini end-to-end (cloud). The on-device
Llama 3.2 3B target is the next phase. The storage and retrieval layer
(SQLite + sqlite-vec + FTS5) was chosen deliberately so the same code
ports to on-device with zero rewrite — the model swap is independent of
the retrieval layer.

---

## Design decisions (the "why")

- **Page-type-aware extraction.** Every page is first classified
  (`graph`, `table`, `text`, `table_of_contents`, `other`), then routed
  to a type-specific schema. A single universal prompt loses
  row/column bindings on dense clinical pages.
- **Per-classification chunking, not per-page.** A page with three
  severity branches becomes three chunks — each chunk is a complete,
  self-contained clinical decision (signs → classification → treatment).
- **Embed-lean / return-rich.** What we embed (a lean discriminative
  string) is *not* what we return (the rich verbatim passage + structured
  JSON payload). Lean strings keep sibling branches separable in vector
  space; rich payloads preserve verbatim doses, footnotes, and an audit
  trail.
- **Hybrid search (vector + BM25, fused with RRF).** Pure dense search
  blurs drug names (amoxicillin near azithromycin), which for a clinical
  tool is a safety issue. BM25 preserves exact-term recall.
- **SQLite + sqlite-vec + FTS5 as the store.** Embedded, on-device
  portable, ships inside the mobile app with no rewrite. Not Neo4j (won't
  ship on mobile), not a managed cloud DB (breaks the offline goal).
- **Structured JSON is the single source of truth.** Lean string,
  display text, and metadata are deterministic projections of the JSON,
  so they can't drift from each other.
- **Verbatim text throughout.** No paraphrasing of treatments, doses,
  or classifications. For clinical decision support, paraphrase = harm
  risk.
- **Two-call extraction for hard pages.** Schema extraction →
  deterministic validation → image-grounded repair (only when validation
  finds problems).

---

## Notebooks in this folder

### `pdf_extraction_experiment.ipynb`
Produces `data/page_classification.json` and `data/all_extracted/*.json|.md`.

| Section | What it does |
|---|---|
| 1–5 | Config, imports, helpers, Azure OpenAI client |
| 6–9 | Per-page test + batch universal-Markdown extraction (used for `text` pages) |
| 10 | Page-type classifier — scaffold, single-page test, save, batch classify |
| 11 | Graph-type extraction — ASSESS → arrow condition → CLASSIFY+TREAT, with `sign_quantifier`, treatment `condition` guards, footnote bindings, severity from colour, `cross_references` |
| 12 | Table-type extraction — `schedule` / `matrix` / `simple` + `instruction_blocks` + `callouts` + `footnotes` |
| 13 | Outlier extractor (`table_of_contents` + `other`, one adaptive prompt) and `extract_text()` for `text`-type pages |
| 14 | End-to-end orchestrator — reads `page_classification.json`, routes each page to its extractor, writes outputs. Knobs: `ONLY_PAGES`, `LIMIT`, `ONLY_TYPES`, `FORCE`. Resumable, crash-safe (saves per page + manifest) |

### `rag_retrieval_test.ipynb`
Indexes the extracted JSON into SQLite and tests hybrid retrieval.

| Section | What it does |
|---|---|
| 1 | Setup (paths, `EMBED_MODEL`, DB path) |
| 2 | Chunking — per page-type, derives lean string + display text + typed core + flexible `meta` + full JSON payload + deterministic `chunk_id` |
| 3 | Embedding — `all-MiniLM-L6-v2` (384-dim; swap-ready to a 768-dim model) |
| 4 | Database schema — `chunks` table, `vec_chunks` (sqlite-vec virtual table), `chunks_fts` (FTS5). Includes `reset_db()` |
| 5 | Page-selectable, idempotent ingestion — set `PAGES`, re-runs replace per page |
| 6 | Hybrid `search(query, k, severity=, page_type=)` — vector KNN + BM25, fused with RRF |

Other notebooks in this folder (`chunking_eval`, `chunking_experiments`,
`qa_response_test`, `rag_store`, `run_rag_eval.py`) cover adjacent
experiments outside the scope of this README.

---

## Data outputs

| Path | Contents |
|---|---|
| `data/page_classification.json` | `[{page_no, type}]` — classification scaffold for all 80 pages |
| `data/all_extracted/page_NNN.json` | Per-page structured extraction (source of truth) |
| `data/all_extracted/page_NNN.md` | Rendered RAG passages for the page |
| `data/all_extracted/_manifest.json` | Per-page run status |
| `data/rag.db` | SQLite with `chunks` + `vec_chunks` + `chunks_fts` |
| `data/xref_index.json` | Title → page index from `table_of_contents` pages |

---

## Setup

### Python environment
```bash
python -m venv clinical-support
.\clinical-support\Scripts\activate          # Windows
# source clinical-support/bin/activate       # Linux/Mac

pip install openai pymupdf pillow sentence-transformers sqlite-vec numpy python-dotenv
```

### Credentials (do **not** commit)
Create a `.env` at the project root:
```
AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=2024-12-01-preview
AZURE_DEPLOYMENT_NAME=gpt-5-mini
```

Add to `.gitignore`:
```
.env
.venv/
clinical-support/
data/raw/
data/rag.db
data/all_extracted/
data/extracted/
models/
__pycache__/
*.ipynb_checkpoints/
```

In Section 1 of `pdf_extraction_experiment.ipynb`, load these via
`os.getenv` / `python-dotenv` rather than hard-coding the key.

---

## How to run

### Extraction (one-time per booklet)
1. Open `pdf_extraction_experiment.ipynb`.
2. Run the definition cells once (no API cost): Sections 1, 3, 4 helpers,
   Section 4 prompt cell, Section 5 client, then the **prompt + functions**
   cells inside Sections 11, 12, and 13.
3. **Section 10** — initialise the classification scaffold, then run the
   batch classifier to fill `type` for all 80 pages.
4. **Section 14** — set `ONLY_PAGES` (or leave `None`), run.
   Outputs land in `data/all_extracted/`.

### Retrieval test
1. Open `rag_retrieval_test.ipynb`.
2. Uncomment the pip install line if `sentence-transformers` /
   `sqlite-vec` are missing.
3. Run cells top-to-bottom. Default `PAGES = [6, 7]` for a smoke test.
4. Widen `PAGES` (e.g. `list(range(5, 16))`) and re-run Section 5 —
   ingestion is idempotent per page.
5. Use Section 6:
   `search("your clinical query", k=5, severity="SEVERE", page_type="graph")`.

---

## Page type taxonomy

| Type | Definition |
|---|---|
| `graph` | Decision / flow chart — ASSESS → arrow → colour-coded CLASSIFY+TREAT |
| `table` | Data grid — dosing tables, schedules, interpretation matrices |
| `text` | Narrative / counselling prose or recording form |
| `table_of_contents` | Index page — feeds the xref resolver, not embedded for RAG |
| `other` | Cover, blank, unclassifiable; `include_in_rag` and `possible_misclassification` flags control downstream handling |

---

## Status & known issues

- **80-page classification scaffold** built (`page_classification.json`).
- **12 pages extracted** into `data/all_extracted/` (pages 5–15 plus 17).
- **Retrieval smoke test:** 8/10 queries returned the right chunk on
  the first pass; 2 misses pending diagnosis.
- **Pages 6, 7, 15, 17** were extracted by the early per-type test
  runners *before* the graph-schema fix that introduced `sign_quantifier`
  / `sign_min` and the treatment `condition` field. Their JSON shows
  the known quantifier-leak symptom. Re-run them through the orchestrator
  for full-pipeline consistency.
- **Frontend tested on Windows UI only.** Mobile testing has not started.

---

## Roadmap

- Diagnose the 2 retrieval misses (classify as ranking / representation /
  stale-data; apply the matching cheap fix first).
- A/B test 768-dim embedding model (`bge-base` / `mpnet-base`) vs the
  current 384-dim `all-MiniLM-L6-v2`.
- Re-extract pages 6, 7, 15, 17 with the updated schemas for consistency.
- Scale extraction to the full 80 pages and ingest into the RAG store.
- Add additional WHO source documents.
- Mobile port: package SQLite + sqlite-vec + on-device Llama 3.2 3B (Q4)
  + on-device embedding model (ONNX MiniLM or similar).

---

## Safety notice

This is a clinical decision *support* tool. Extraction preserves verbatim
treatment text, doses, and footnote caveats, and retrieval returns those
verbatim payloads — but the system does not replace clinical judgement
and is not approved for diagnostic use. Critical decisions must be
verified by a qualified clinician.
