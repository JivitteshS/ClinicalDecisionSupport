"""
RAG Retrieval Evaluation
Ingests pages 5-15, 17 from all_extracted/, runs 30 clinical questions,
stores questions + results in SQLite, and generates an HTML report.
"""

import os, json, sqlite3, datetime, html
import numpy as np
import sqlite_vec
from sentence_transformers import SentenceTransformer

# ── Config ─────────────────────────────────────────────────────────────────
SOURCE_DIR  = os.path.join(os.path.dirname(__file__), "..", "data", "all_extracted")
DB_PATH     = os.path.join(os.path.dirname(__file__), "..", "data", "rag.db")
REPORT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "rag_eval_report.html")
SOURCE_DOC  = "imci"
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM   = 384
PAGES       = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17]  # exclude 16 (not in all_extracted)
K           = 5   # top-K for hit detection
RRF_K       = 60

# ── Embedding ───────────────────────────────────────────────────────────────
print("Loading embedding model …")
_model = SentenceTransformer(EMBED_MODEL)

def embed(texts):
    return _model.encode(list(texts), normalize_embeddings=True,
                         show_progress_bar=False).astype("float32")

# ── Chunking helpers ────────────────────────────────────────────────────────
SEV_SHORT = {
    "VERY SEVERE": "severe, urgent referral",
    "SEVERE": "severe, urgent referral",
    "SEVERE/VERY SEVERE": "severe, urgent referral",
    "MODERATE": "moderate, treat at facility",
    "MILD": "mild, home care",
}
SEMI = "; "
PIPE = " | "
NL   = chr(10)

def _find_page_file(page_no):
    for name in (f"page_{page_no}.json", f"page_{page_no:03d}.json"):
        p = os.path.join(SOURCE_DIR, name)
        if os.path.exists(p):
            return p
    return None

def _page_type(obj):
    t = obj.get("type") or (obj.get("_meta") or {}).get("type")
    if t in ("graph", "table", "text", "table_of_contents", "other"):
        return t
    if "classification_groups" in obj: return "graph"
    if "tables" in obj or "instruction_blocks" in obj or "callouts" in obj: return "table"
    if "page_kind" in obj or "toc_entries" in obj or "verbatim_text" in obj: return "other"
    if "markdown" in obj: return "text"
    return "other"

def _inline_footnotes(text, fns):
    if not text or not fns:
        return text
    seen, i = [], 0
    while i < len(text):
        if text[i] == "*":
            j = i
            while j < len(text) and text[j] == "*":
                j += 1
            tok = text[i:j]
            if tok in fns and tok not in seen:
                seen.append(tok)
            i = j
        else:
            i += 1
    for tok in seen:
        text = text + " (" + tok + " " + fns[tok] + ")"
    return text

def _clean_symptom(s):
    s = (s or "").strip().rstrip("?").strip()
    low = s.lower()
    for pre in ("does the child have ", "does the young infant have ", "check for ", "the child has "):
        if low.startswith(pre):
            return s[len(pre):]
    return s

def _mk(cid, page_no, ptype, kind, lean, display, core, meta, payload):
    return {"chunk_id": cid, "source_doc": SOURCE_DOC, "page_no": page_no,
            "page_type": ptype, "kind": kind, "lean_text": lean,
            "display_text": display, "core": core, "meta": meta, "payload": payload}

def _graph_chunks(obj, page_no):
    fns  = obj.get("footnotes") or {}
    sym  = _clean_symptom(obj.get("symptom_question"))
    sec  = obj.get("section_heading")
    a    = obj.get("assess") or {}
    ask  = SEMI.join(a.get("ask") or [])
    llf  = SEMI.join(a.get("look_listen_feel") or [])
    callo = SEMI.join(a.get("callouts") or [])
    rules = []
    for r in obj.get("measurement_rules") or []:
        bands = ", ".join(str(b.get("age_band")) + ": " + str(b.get("threshold"))
                          for b in r.get("by_age") or [])
        rules.append(str(r.get("name")) + " (" + bands + ")")
    rules_txt = SEMI.join(rules)
    procs = SEMI.join("If " + str(p.get("condition")) + ": " + str(p.get("action"))
                      for p in obj.get("pre_classification_procedures") or [])
    xrefs = SEMI.join(obj.get("cross_references") or [])
    out = []
    for gi, g in enumerate(obj.get("classification_groups") or []):
        routing = g.get("routing_condition") or ""
        for ci, c in enumerate(g.get("classifications") or []):
            name       = c.get("classification_name") or ""
            sev        = (c.get("severity_level") or "").upper()
            sev_phrase = SEV_SHORT.get(sev, sev.lower())
            signs      = c.get("triggering_signs") or []
            q          = c.get("sign_quantifier")
            logic      = (c.get("sign_logic") or "ANY").upper()
            n          = c.get("sign_min")
            if q:
                sign_clause = str(q).rstrip(":") + ": " + SEMI.join(signs)
            elif logic == "N_OF" and isinstance(n, int):
                sign_clause = str(n) + " of: " + SEMI.join(signs)
            elif logic == "ALL":
                sign_clause = "all of: " + SEMI.join(signs)
            else:
                sign_clause = "any of: " + SEMI.join(signs)
            tx_actions, tx_display = [], []
            for t in c.get("treatments") or []:
                txt   = (t.get("text") or "").strip()
                if not txt: continue
                guard    = t.get("condition")
                is_guard = txt.upper() == "OR" or txt.endswith(":")
                if not is_guard:
                    tx_actions.append(txt)
                line = ("[" + str(guard).rstrip(":") + "] " + txt) if guard else txt
                for fr in t.get("footnote_refs") or []:
                    if fr in fns:
                        line = line + " (" + fr + " " + fns[fr] + ")"
                tx_display.append(line)
            topic = sym + ((" -- " + routing) if routing else "")
            lean = (topic + ". " + name + " (" + sev_phrase + "). Triggers: "
                    + sign_clause + ". Treatment: " + SEMI.join(tx_actions) + ".")
            if c.get("referral_required"):
                lean += " Referral required."
            parts = []
            if sec:        parts.append("[" + sec + "]")
            parts.append("Symptom: " + (obj.get("symptom_question") or ""))
            if routing:    parts.append("Routing condition: " + routing + ".")
            if ask:        parts.append("Ask: " + ask + ".")
            if llf:        parts.append("Look/listen/feel: " + llf + ".")
            if callo:      parts.append("Note: " + callo + ".")
            if rules_txt:  parts.append("Thresholds: " + rules_txt + ".")
            if procs:      parts.append("Before classifying: " + procs + ".")
            parts.append("CLASSIFY as " + name + " (" + sev_phrase + ") if " + sign_clause + ".")
            parts.append("Treatment: " + PIPE.join(tx_display))
            if c.get("follow_up"):
                parts.append("Follow-up: " + str(c.get("follow_up")) + ".")
            if c.get("referral_required") is not None:
                parts.append("Referral required: " + ("yes" if c.get("referral_required") else "no") + ".")
            if xrefs: parts.append("Defined elsewhere: " + xrefs + ".")
            display = " ".join(parts)
            cid = SOURCE_DOC + ":" + ("%03d" % page_no) + ":graph:g" + str(gi) + "c" + str(ci)
            out.append(_mk(cid, page_no, "graph", "classification", lean, display,
                           {"classification_name": name, "severity": sev or None,
                            "referral_required": c.get("referral_required"),
                            "table_title": None, "table_kind": None},
                           {"routing_condition": routing, "color": c.get("color"),
                            "symptom": sym, "signs": signs},
                           c))
    return out

def _table_chunks(obj, page_no):
    fns = obj.get("footnotes") or {}
    sec = obj.get("section_heading") or ""
    pfx = ("[" + sec + "] ") if sec else ""
    out = []
    for ti, t in enumerate(obj.get("tables") or []):
        title = t.get("title") or ""
        kind  = t.get("kind")
        rk    = t.get("row_key") or "row"
        cols  = t.get("column_headers") or []
        for ri, r in enumerate(t.get("rows") or []):
            k     = r.get("key", "")
            cells = r.get("cells") or {}
            if kind == "matrix":
                for cj, h in enumerate(cols):
                    val = cells.get(h, "")
                    if not val: continue
                    lean = title + ". " + rk + "=" + str(k) + "; " + str(h) + ": " + str(val)
                    disp = _inline_footnotes(pfx + title + ". For " + rk + " = " + str(k)
                                             + ", when " + str(h) + ": " + str(val), fns)
                    cid = SOURCE_DOC + ":" + ("%03d" % page_no) + ":table:t" + str(ti) + "r" + str(ri) + "c" + str(cj)
                    out.append(_mk(cid, page_no, "table", "matrix_cell", lean, disp,
                                   {"classification_name": None, "severity": None,
                                    "referral_required": None, "table_title": title, "table_kind": kind},
                                   {"row_key": rk, "row": k, "column": h}, r))
            else:
                if cols:
                    joined = SEMI.join(str(h) + ": " + str(cells.get(h, "")) for h in cols)
                else:
                    joined = SEMI.join(str(kk) + ": " + str(vv) for kk, vv in cells.items())
                lean = title + ". " + rk + " " + str(k) + ": " + joined
                disp = _inline_footnotes(pfx + title + ". " + rk + " " + str(k) + ": " + joined, fns)
                cid = SOURCE_DOC + ":" + ("%03d" % page_no) + ":table:t" + str(ti) + "r" + str(ri)
                out.append(_mk(cid, page_no, "table", "table_row", lean, disp,
                               {"classification_name": None, "severity": None,
                                "referral_required": None, "table_title": title, "table_kind": kind},
                               {"row_key": rk, "row": k}, r))
    for bi, b in enumerate(obj.get("instruction_blocks") or []):
        head = b.get("heading")
        body = b.get("text", "")
        lean = ((head + ": ") if head else "") + body
        disp = _inline_footnotes(pfx + lean, fns)
        cid  = SOURCE_DOC + ":" + ("%03d" % page_no) + ":instr:" + str(bi)
        out.append(_mk(cid, page_no, "table", "instruction", lean, disp,
                       {"classification_name": None, "severity": None, "referral_required": None,
                        "table_title": head, "table_kind": "instruction"},
                       {"heading": head}, b))
    for qi, c in enumerate(obj.get("callouts") or []):
        cid = SOURCE_DOC + ":" + ("%03d" % page_no) + ":callout:" + str(qi)
        out.append(_mk(cid, page_no, "table", "callout", c, (pfx + c).strip(),
                       {"classification_name": None, "severity": None, "referral_required": None,
                        "table_title": None, "table_kind": "callout"}, {}, {"text": c}))
    return out

def _outlier_chunks(obj, page_no):
    if obj.get("page_kind") == "table_of_contents":
        return []
    if obj.get("include_in_rag") or obj.get("possible_misclassification"):
        txt = (obj.get("verbatim_text") or "").strip()
        if not txt: return []
        title = obj.get("title") or obj.get("summary") or "page"
        lean  = title + ". " + (obj.get("summary") or txt[:200])
        cid   = SOURCE_DOC + ":" + ("%03d" % page_no) + ":other:0"
        return [_mk(cid, page_no, "other", "other", lean, txt,
                    {"classification_name": None, "severity": None, "referral_required": None,
                     "table_title": None, "table_kind": None},
                    {"page_kind": obj.get("page_kind"),
                     "possible_misclassification": obj.get("possible_misclassification")}, obj)]
    return []

def _text_chunks(obj, page_no):
    md_txt = obj.get("markdown") or ""
    sections, head, cur = [], None, []
    for ln in md_txt.splitlines():
        if ln.lstrip().startswith("#"):
            if cur:
                sections.append((head, NL.join(cur).strip()))
            head, cur = ln.lstrip("#").strip(), []
        else:
            cur.append(ln)
    if cur:
        sections.append((head, NL.join(cur).strip()))
    if not sections:
        sections = [(None, md_txt.strip())]
    out = []
    for si, (h, body) in enumerate(sections):
        if not body and not h: continue
        lean = ((h + ": ") if h else "") + body[:300]
        disp = ((h + NL) if h else "") + body
        cid  = SOURCE_DOC + ":" + ("%03d" % page_no) + ":text:" + str(si)
        out.append(_mk(cid, page_no, "text", "text_section", lean, disp,
                       {"classification_name": None, "severity": None, "referral_required": None,
                        "table_title": h, "table_kind": None},
                       {"heading": h}, {"heading": h, "body": body}))
    return out

def page_to_chunks(page_no):
    p = _find_page_file(page_no)
    if not p:
        print(f"  ! no file for page {page_no}")
        return []
    obj = json.load(open(p, encoding="utf-8"))
    pt  = _page_type(obj)
    return {"graph": _graph_chunks, "table": _table_chunks,
            "text": _text_chunks}.get(pt, _outlier_chunks)(obj, page_no)

# ── Database setup ──────────────────────────────────────────────────────────
print("Opening DB:", DB_PATH)
conn = sqlite3.connect(DB_PATH)
conn.enable_load_extension(True)
sqlite_vec.load(conn)
conn.enable_load_extension(False)

conn.executescript(f"""
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chunk_id TEXT UNIQUE,
  source_doc TEXT, page_no INTEGER, page_type TEXT, kind TEXT,
  classification_name TEXT, severity TEXT, referral_required INTEGER,
  table_title TEXT, table_kind TEXT,
  lean_text TEXT, display_text TEXT, meta_json TEXT, payload_json TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{EMBED_DIM}]);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, body);
""")

conn.executescript("""
CREATE TABLE IF NOT EXISTS test_questions (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  question_no   INTEGER UNIQUE,
  question      TEXT NOT NULL,
  exp_page      INTEGER,
  exp_class     TEXT,
  topic         TEXT,
  note          TEXT
);
CREATE TABLE IF NOT EXISTS test_runs (
  id              INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id          TEXT UNIQUE,
  run_timestamp   TEXT,
  pages_ingested  TEXT,
  k               INTEGER,
  embed_model     TEXT,
  total_questions INTEGER,
  hits            INTEGER,
  score_pct       REAL
);
CREATE TABLE IF NOT EXISTS test_results (
  id                   INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id               TEXT,
  question_id          INTEGER,
  question_no          INTEGER,
  is_hit               INTEGER,
  top_chunk_id         TEXT,
  top_page             INTEGER,
  top_classification   TEXT,
  top_rrf              REAL,
  top_in_vec           INTEGER,
  top_in_bm25          INTEGER,
  all_results_json     TEXT,
  FOREIGN KEY (run_id)       REFERENCES test_runs(run_id),
  FOREIGN KEY (question_id)  REFERENCES test_questions(id)
);
""")
conn.commit()
print("DB schema ready")

# ── Ingestion ───────────────────────────────────────────────────────────────
def ingest_pages(page_nos):
    total = 0
    for pno in page_nos:
        rows = conn.execute(
            "SELECT id, chunk_id FROM chunks WHERE source_doc=? AND page_no=?",
            (SOURCE_DOC, pno)).fetchall()
        if rows:
            ids    = [r[0] for r in rows]
            qmarks = ",".join("?" * len(ids))
            conn.executemany("DELETE FROM vec_chunks WHERE rowid=?", [(i,) for i in ids])
            conn.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(r[1],) for r in rows])
            conn.execute(f"DELETE FROM chunks WHERE id IN ({qmarks})", ids)
        chs = page_to_chunks(pno)
        if not chs:
            print(f"  page {pno}: 0 chunks")
            continue
        vecs = embed([c["lean_text"] for c in chs])
        for c, v in zip(chs, vecs):
            cur = conn.execute(
                "INSERT INTO chunks (chunk_id, source_doc, page_no, page_type, kind, "
                "classification_name, severity, referral_required, table_title, table_kind, "
                "lean_text, display_text, meta_json, payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (c["chunk_id"], c["source_doc"], c["page_no"], c["page_type"], c["kind"],
                 c["core"]["classification_name"], c["core"]["severity"],
                 (1 if c["core"]["referral_required"] else 0) if c["core"]["referral_required"] is not None else None,
                 c["core"]["table_title"], c["core"]["table_kind"],
                 c["lean_text"], c["display_text"],
                 json.dumps(c["meta"], ensure_ascii=False),
                 json.dumps(c["payload"], ensure_ascii=False)))
            rid = cur.lastrowid
            conn.execute("INSERT INTO vec_chunks (rowid, embedding) VALUES (?, ?)",
                         (rid, sqlite_vec.serialize_float32(list(map(float, v)))))
            conn.execute("INSERT INTO chunks_fts (chunk_id, body) VALUES (?, ?)",
                         (c["chunk_id"], c["lean_text"] + " " + c["display_text"]))
        conn.commit()
        total += len(chs)
        print(f"  page {pno:>2}: {len(chs):>2} chunks ({chs[0]['page_type']})")
    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    print(f"Ingested {total} chunks this run; {n} total in DB")

print("\n--- Ingesting pages", PAGES, "---")
ingest_pages(PAGES)

# ── Retrieval ───────────────────────────────────────────────────────────────
def _fts_query(q):
    terms = "".join(ch if ch.isalnum() else " " for ch in q).split()
    return " OR ".join(terms) if terms else q

def search(query, k=K, n=30, severity=None, page_type=None):
    qv  = embed([query])[0]
    vec = conn.execute(
        "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?",
        (sqlite_vec.serialize_float32(list(map(float, qv))), n)).fetchall()
    id2cid   = dict(conn.execute("SELECT id, chunk_id FROM chunks").fetchall())
    vec_rank = {id2cid[r]: i for i, (r, _) in enumerate(vec) if r in id2cid}

    fts = conn.execute(
        "SELECT chunk_id, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? "
        "ORDER BY 2 LIMIT ?", (_fts_query(query), n)).fetchall()
    fts_rank = {cid: i for i, (cid, _) in enumerate(fts)}

    fused = {}
    for cid, r in vec_rank.items():
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
    for cid, r in fts_rank.items():
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)

    order   = sorted(fused.items(), key=lambda x: -x[1])
    results = []
    for cid, sc in order:
        row = conn.execute(
            "SELECT page_no, page_type, classification_name, severity, display_text "
            "FROM chunks WHERE chunk_id=?", (cid,)).fetchone()
        if not row: continue
        pno, ptype, cname, sev, disp = row
        if severity  and (sev  or "").upper() != severity.upper():  continue
        if page_type and ptype != page_type:                         continue
        results.append({"chunk_id": cid, "rrf": round(sc, 4), "page": pno,
                        "type": ptype, "classification": cname, "severity": sev,
                        "in_vec": cid in vec_rank, "in_bm25": cid in fts_rank,
                        "text": disp})
        if len(results) >= k:
            break
    return results

# ── 30 Test Questions ───────────────────────────────────────────────────────
QUESTIONS = [
    # ── page 005 : General Danger Signs ──────────────────────────────────
    dict(no=1,  topic="General Danger Signs",
         q="What are the general danger signs to check when assessing a sick child aged 2 months to 5 years?",
         exp_page=5, exp_class="VERY SEVERE DISEASE",
         note="Any GDS → VERY SEVERE DISEASE → urgent referral"),
    dict(no=2,  topic="General Danger Signs",
         q="A child is convulsing at the time of the clinic visit. What is the first treatment to give immediately?",
         exp_page=5, exp_class="VERY SEVERE DISEASE",
         note="Convulsing now → give diazepam, then complete assessment"),
    dict(no=3,  topic="General Danger Signs",
         q="A child vomits everything and cannot keep fluids down. What classification applies and what must happen before referral?",
         exp_page=5, exp_class="VERY SEVERE DISEASE",
         note="Vomits everything = GDS → VERY SEVERE DISEASE → pre-referral tx then refer"),

    # ── page 006 : Cough / Difficult Breathing ────────────────────────────
    dict(no=4,  topic="Cough / Difficult Breathing",
         q="A 9-month-old is calm but has stridor at rest. What is the IMCI classification and what should be done?",
         exp_page=6, exp_class="SEVERE PNEUMONIA OR VERY SEVERE DISEASE",
         note="Stridor in calm child → SEVERE PNEUMONIA OR VERY SEVERE DISEASE → refer urgently"),
    dict(no=5,  topic="Cough / Difficult Breathing",
         q="A 2-year-old has chest indrawing and fast breathing. What antibiotic should be given and for how long?",
         exp_page=6, exp_class="PNEUMONIA",
         note="Chest indrawing → PNEUMONIA → oral amoxicillin 5 days"),
    dict(no=6,  topic="Cough / Difficult Breathing",
         q="What is the fast breathing threshold in breaths per minute used to classify pneumonia in a 14-month-old child?",
         exp_page=6, exp_class=None,
         note="12m–5y: ≥40 breaths/min = fast breathing"),
    dict(no=7,  topic="Cough / Difficult Breathing",
         q="A child has cough but no chest indrawing and no fast breathing. What is the correct IMCI classification and management?",
         exp_page=6, exp_class="COUGH OR COLD",
         note="No danger signs → COUGH OR COLD → safe remedy, follow-up 5 days"),
    dict(no=8,  topic="Cough / Difficult Breathing",
         q="When should a rapid-acting bronchodilator trial be given before classifying a child who is wheezing?",
         exp_page=6, exp_class=None,
         note="Wheezing + fast breathing/chest indrawing → try bronchodilator up to 3 times before classifying"),

    # ── page 007 : Diarrhoea / Dehydration ───────────────────────────────
    dict(no=9,  topic="Diarrhoea / Dehydration",
         q="A child is lethargic, has sunken eyes, cannot drink, and the skin pinch returns very slowly. What is the dehydration classification?",
         exp_page=7, exp_class="SEVERE DEHYDRATION",
         note="2+ severe signs → SEVERE DEHYDRATION → Plan C or urgent referral"),
    dict(no=10, topic="Diarrhoea / Dehydration",
         q="A child with diarrhoea is restless and irritable, has sunken eyes, and is drinking eagerly. What dehydration treatment plan applies?",
         exp_page=7, exp_class="SOME DEHYDRATION",
         note="2+ moderate signs → SOME DEHYDRATION → Plan B"),
    dict(no=11, topic="Diarrhoea / Dehydration",
         q="A child has had diarrhoea for 16 days with no signs of dehydration. What is the IMCI classification and treatment?",
         exp_page=7, exp_class="PERSISTENT DIARRHOEA",
         note="14+ days, no dehydration → PERSISTENT DIARRHOEA → multivitamins + zinc 14 days"),
    dict(no=12, topic="Diarrhoea / Dehydration",
         q="A child has blood in the stool. What antibiotic should be given and for how long?",
         exp_page=7, exp_class="DYSENTERY",
         note="Blood in stool → DYSENTERY → ciprofloxacin 3 days"),
    dict(no=13, topic="Diarrhoea / Dehydration",
         q="A child has had diarrhoea for more than 2 weeks and shows signs of dehydration. Should they be referred to hospital?",
         exp_page=7, exp_class="SEVERE PERSISTENT DIARRHOEA",
         note="14+ days + dehydration present → SEVERE PERSISTENT DIARRHOEA → refer urgently"),

    # ── page 008 : Fever / Malaria / Measles ─────────────────────────────
    dict(no=14, topic="Fever / Malaria",
         q="A child with fever has a stiff neck. What is the IMCI classification and what treatments must be given?",
         exp_page=8, exp_class="VERY SEVERE FEBRILE DISEASE",
         note="Stiff neck or GDS → VERY SEVERE FEBRILE DISEASE → artesunate/quinine + antibiotic + refer"),
    dict(no=15, topic="Fever / Malaria",
         q="A child has fever and a positive malaria rapid diagnostic test. What is the first-line oral treatment?",
         exp_page=8, exp_class="MALARIA",
         note="Positive malaria test → MALARIA → recommended first-line oral antimalarial"),
    dict(no=16, topic="Fever / Malaria",
         q="What is the axillary temperature threshold in degrees Celsius that defines fever according to IMCI?",
         exp_page=8, exp_class=None,
         note="Fever threshold: axillary 37.5°C or above"),
    dict(no=17, topic="Measles",
         q="A child had measles 2 months ago and now presents with clouding of the cornea. What is the classification?",
         exp_page=8, exp_class="SEVERE COMPLICATED MEASLES***",
         note="Clouding of cornea or deep mouth ulcers → SEVERE COMPLICATED MEASLES → refer urgently"),
    dict(no=18, topic="Measles",
         q="A child with measles has pus draining from the eye and mouth ulcers. What treatments should be given?",
         exp_page=8, exp_class="MEASLES WITH EYE OR MOUTH COMPLICATIONS****",
         note="Pus from eye or mouth ulcers → Vitamin A + tetracycline ointment/gentian violet"),

    # ── page 009 : Ear Problem ────────────────────────────────────────────
    dict(no=19, topic="Ear Problem",
         q="A child has a tender swelling behind the ear. What is the IMCI classification and what action is required?",
         exp_page=9, exp_class="MASTOIDITIS",
         note="Tender swelling behind ear → MASTOIDITIS → antibiotics + paracetamol + refer urgently"),
    dict(no=20, topic="Ear Problem",
         q="Pus has been draining from a child's ear for 10 days. What is the classification and how long should antibiotics be given?",
         exp_page=9, exp_class="ACUTE EAR INFECTION",
         note="Discharge < 14 days → ACUTE EAR INFECTION → antibiotics 5 days + wicking"),
    dict(no=21, topic="Ear Problem",
         q="Pus has been draining from a child's ear continuously for 3 weeks. What is the classification and treatment?",
         exp_page=9, exp_class="CHRONIC EAR INFECTION",
         note="Discharge ≥ 14 days → CHRONIC EAR INFECTION → topical quinolone eardrops 14 days + wicking"),

    # ── page 010 : Acute Malnutrition ─────────────────────────────────────
    dict(no=22, topic="Acute Malnutrition",
         q="A child has MUAC of 110 mm and cannot finish the RUTF appetite test portion. What is the classification and management?",
         exp_page=10, exp_class="COMPLICATED SEVERE ACUTE MALNUTRITION",
         note="MUAC < 115 mm + cannot finish RUTF → COMPLICATED SAM → refer urgently"),
    dict(no=23, topic="Acute Malnutrition",
         q="A child has WFH/L z-score of -3.5 and successfully finishes the RUTF appetite test. What is the treatment?",
         exp_page=10, exp_class="UNCOMPLICATED SEVERE ACUTE MALNUTRITION",
         note="WFH/L < -3 + can finish RUTF → UNCOMPLICATED SAM → oral antibiotics + RUTF + follow-up 7 days"),
    dict(no=24, topic="Acute Malnutrition",
         q="What MUAC measurement range in millimetres defines moderate acute malnutrition in IMCI?",
         exp_page=10, exp_class="MODERATE ACUTE MALNUTRITION",
         note="MUAC 115–124 mm → MODERATE ACUTE MALNUTRITION"),

    # ── page 011 : Anaemia ────────────────────────────────────────────────
    dict(no=25, topic="Anaemia",
         q="A child has severe palmar pallor. What is the IMCI classification and what must be done?",
         exp_page=11, exp_class="Pink: SEVERE ANAEMIA",
         note="Severe palmar pallor → SEVERE ANAEMIA → refer urgently to hospital"),
    dict(no=26, topic="Anaemia",
         q="A child shows some palmar pallor but not severe. What medications should be prescribed?",
         exp_page=11, exp_class="Yellow: ANAEMIA",
         note="Some pallor → ANAEMIA → iron + mebendazole (if ≥1 year) + follow-up 14 days"),

    # ── page 012 : HIV Infection ──────────────────────────────────────────
    dict(no=27, topic="HIV Infection",
         q="An 18-month-old child has a positive serological HIV test. What is the IMCI classification and initial treatment?",
         exp_page=12, exp_class="CONFIRMED HIV INFECTION",
         note="Positive serological test ≥18 months → CONFIRMED HIV INFECTION → initiate ART + cotrimoxazole"),
    dict(no=28, topic="HIV Infection",
         q="A mother is HIV positive but her child has not yet been tested. What classification applies to the child?",
         exp_page=12, exp_class="HIV EXPOSED",
         note="HIV+ mother, child untested → HIV EXPOSED → cotrimoxazole + ARV prophylaxis + virological test"),

    # ── page 013 : Immunization / Vitamin A / Deworming ──────────────────
    dict(no=29, topic="Immunization",
         q="At what age is the measles vaccine scheduled in the IMCI immunization schedule, and is a second dose mentioned?",
         exp_page=13, exp_class=None,
         note="Measles vaccine at 9 months; second dose at any opportunistic moment ≥1 month after first"),

    # ── page 017 : Oral Drug Instructions ────────────────────────────────
    dict(no=30, topic="Oral Drug Instructions",
         q="How many puffs of salbutamol via spacer should be given, and how many times may this be repeated before classifying a child with cough?",
         exp_page=17, exp_class=None,
         note="2 puffs salbutamol, up to 3 times every 15 minutes before classifying pneumonia"),
]

# ── Insert questions into DB ────────────────────────────────────────────────
print("\n--- Storing test questions in DB ---")
for q in QUESTIONS:
    conn.execute("""
        INSERT INTO test_questions (question_no, question, exp_page, exp_class, topic, note)
        VALUES (?,?,?,?,?,?)
        ON CONFLICT(question_no) DO UPDATE SET
          question=excluded.question, exp_page=excluded.exp_page,
          exp_class=excluded.exp_class, topic=excluded.topic, note=excluded.note
    """, (q["no"], q["q"], q["exp_page"], q["exp_class"], q["topic"], q["note"]))
conn.commit()
print(f"  {len(QUESTIONS)} questions stored in test_questions table")

# ── Evaluation run ──────────────────────────────────────────────────────────
def _is_hit(results, exp_page, exp_class):
    for r in results:
        if r["page"] != exp_page:
            continue
        if exp_class is None:
            return True
        if (r["classification"] or "").upper() == exp_class.upper():
            return True
    return False

RUN_ID = datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S")
run_ts = datetime.datetime.now().isoformat()

print(f"\n--- Running evaluation (run_id={RUN_ID}, K={K}) ---")
SEP = "-" * 120
print(f"\n{'#':<4} {'HIT':<5} {'Top result (page | classification)':<50} Question (truncated to 70 chars)")
print(SEP)

hits       = 0
eval_rows  = []
for item in QUESTIONS:
    qrow = conn.execute("SELECT id FROM test_questions WHERE question_no=?",
                        (item["no"],)).fetchone()
    qid  = qrow[0] if qrow else None

    results = search(item["q"], k=K)
    hit     = _is_hit(results, item["exp_page"], item["exp_class"])
    hits   += hit

    top  = results[0] if results else {}
    label = f"p{top.get('page','?')} | {(top.get('classification') or top.get('type','?'))[:38]}"
    print(f"{item['no']:<4} {'HIT' if hit else 'MISS':<5} {label:<50} {item['q'][:70]}")
    if not hit:
        print(f"     Expected : p{item['exp_page']} {item['exp_class'] or '(any chunk)'}  — {item['note']}")
        for r in results[:K]:
            print(f"     Retrieved: p{r['page']} {r.get('classification') or r.get('type')} [rrf={r['rrf']}]")

    eval_rows.append((
        RUN_ID, qid, item["no"], 1 if hit else 0,
        top.get("chunk_id"), top.get("page"), top.get("classification"),
        top.get("rrf"), 1 if top.get("in_vec") else 0, 1 if top.get("in_bm25") else 0,
        json.dumps(results, ensure_ascii=False)
    ))

print(SEP)
score_pct = round(hits / len(QUESTIONS) * 100, 1)
print(f"\nScore: {hits}/{len(QUESTIONS)} ({score_pct}%) questions retrieved the expected chunk in top-{K}")

# Store run summary
conn.execute("""
    INSERT INTO test_runs (run_id, run_timestamp, pages_ingested, k, embed_model,
                           total_questions, hits, score_pct)
    VALUES (?,?,?,?,?,?,?,?)
""", (RUN_ID, run_ts, json.dumps(PAGES), K, EMBED_MODEL, len(QUESTIONS), hits, score_pct))

# Store per-question results
conn.executemany("""
    INSERT INTO test_results (run_id, question_id, question_no, is_hit,
                              top_chunk_id, top_page, top_classification, top_rrf,
                              top_in_vec, top_in_bm25, all_results_json)
    VALUES (?,?,?,?,?,?,?,?,?,?,?)
""", eval_rows)
conn.commit()
print(f"Results stored in DB under run_id='{RUN_ID}'")

# ── HTML Report ─────────────────────────────────────────────────────────────
print(f"\n--- Generating HTML report -> {REPORT_PATH} ---")

def e(s):
    return html.escape(str(s) if s is not None else "—")

# Per-topic summary
topic_stats = {}
for item, row in zip(QUESTIONS, eval_rows):
    t  = item["topic"]
    ok = row[3]
    if t not in topic_stats:
        topic_stats[t] = {"hits": 0, "total": 0}
    topic_stats[t]["total"] += 1
    topic_stats[t]["hits"]  += ok

# Per-page summary
page_stats = {}
for item, row in zip(QUESTIONS, eval_rows):
    pg = item["exp_page"]
    ok = row[3]
    if pg not in page_stats:
        page_stats[pg] = {"hits": 0, "total": 0}
    page_stats[pg]["total"] += 1
    page_stats[pg]["hits"]  += ok

# Collect detailed results
details = []
for item, row in zip(QUESTIONS, eval_rows):
    results = json.loads(row[10])
    details.append({"item": item, "is_hit": row[3], "results": results})

BAR_MAX = 300
def pct_bar(hits, total):
    p   = hits / total if total else 0
    w   = int(p * BAR_MAX)
    col = "#2ecc71" if p >= 0.8 else "#e67e22" if p >= 0.5 else "#e74c3c"
    return (f'<div class="bar-wrap"><div class="bar" style="width:{w}px;background:{col}"></div>'
            f'<span>{hits}/{total} ({p*100:.0f}%)</span></div>')

topic_rows = "".join(
    f"<tr><td>{e(t)}</td><td>{pct_bar(v['hits'], v['total'])}</td></tr>"
    for t, v in topic_stats.items()
)
page_rows = "".join(
    f"<tr><td>Page {pg}</td><td>{pct_bar(v['hits'], v['total'])}</td></tr>"
    for pg, v in sorted(page_stats.items())
)

detail_rows = []
for d in details:
    item     = d["item"]
    is_hit   = d["is_hit"]
    results  = d["results"]
    hit_cls  = "hit" if is_hit else "miss"
    badge    = f'<span class="badge {hit_cls}">{"HIT" if is_hit else "MISS"}</span>'

    top_rows = ""
    for j, r in enumerate(results, 1):
        expected_match = (r["page"] == item["exp_page"] and
                          (item["exp_class"] is None or
                           (r["classification"] or "").upper() == (item["exp_class"] or "").upper()))
        row_cls = ' class="expected-row"' if expected_match else ""
        top_rows += (
            f"<tr{row_cls}>"
            f"<td>{j}</td>"
            f"<td>{r['rrf']:.4f}</td>"
            f"<td>p{r['page']}</td>"
            f"<td>{e(r.get('type'))}</td>"
            f"<td>{e(r.get('classification'))}</td>"
            f"<td>{'✓' if r['in_vec'] else ''}</td>"
            f"<td>{'✓' if r['in_bm25'] else ''}</td>"
            f"<td class='text-cell'>{e(r['text'][:220])}</td>"
            f"</tr>"
        )
    detail_rows.append(f"""
<div class="question-card {hit_cls}-card">
  <div class="q-header">
    <span class="q-num">Q{item['no']}</span>
    {badge}
    <span class="q-topic">{e(item['topic'])}</span>
    <span class="q-page">Page {item['exp_page']}</span>
  </div>
  <div class="q-text">{e(item['q'])}</div>
  <div class="q-meta">
    <b>Expected:</b> p{item['exp_page']} |
    {e(item['exp_class']) if item['exp_class'] else '<em>any chunk on page</em>'} &nbsp;·&nbsp;
    <em>{e(item['note'])}</em>
  </div>
  <table class="result-table">
    <thead><tr><th>Rank</th><th>RRF</th><th>Page</th><th>Type</th>
    <th>Classification</th><th>Vec</th><th>BM25</th><th>Retrieved Text (220 chars)</th></tr></thead>
    <tbody>{top_rows}</tbody>
  </table>
</div>""")

detail_html = "\n".join(detail_rows)

html_out = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>RAG Retrieval Evaluation Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background: #f4f6f9; color: #1a1a2e; margin: 0; padding: 20px; }}
  h1   {{ color: #16213e; border-bottom: 3px solid #0f3460; padding-bottom: 8px; }}
  h2   {{ color: #0f3460; margin-top: 36px; }}
  .meta {{ color: #555; font-size: 0.9em; margin-bottom: 20px; }}
  .scorebox {{ display:inline-block; background:#0f3460; color:#fff;
               padding:12px 28px; border-radius:8px; font-size:2em;
               font-weight:bold; margin:16px 0; letter-spacing:1px; }}
  .summary-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; margin-bottom:32px; }}
  .summary-box  {{ background:#fff; border-radius:8px; padding:20px;
                   box-shadow:0 2px 8px rgba(0,0,0,.08); }}
  table.summary-table {{ width:100%; border-collapse:collapse; }}
  table.summary-table th {{ background:#16213e; color:#fff; padding:8px 12px; text-align:left; }}
  table.summary-table td {{ padding:8px 12px; border-bottom:1px solid #e8ecf0; }}
  .bar-wrap {{ display:flex; align-items:center; gap:8px; }}
  .bar       {{ height:14px; border-radius:4px; min-width:4px; }}
  .question-card {{ background:#fff; border-radius:8px; padding:20px;
                    margin-bottom:20px; box-shadow:0 2px 8px rgba(0,0,0,.08);
                    border-left:5px solid #ccc; }}
  .hit-card  {{ border-left-color:#2ecc71; }}
  .miss-card {{ border-left-color:#e74c3c; }}
  .q-header  {{ display:flex; align-items:center; gap:10px; margin-bottom:10px; flex-wrap:wrap; }}
  .q-num     {{ background:#16213e; color:#fff; border-radius:4px;
                padding:2px 8px; font-weight:bold; font-size:.85em; }}
  .badge     {{ border-radius:4px; padding:2px 10px; font-weight:bold;
                font-size:.85em; color:#fff; }}
  .badge.hit  {{ background:#2ecc71; }}
  .badge.miss {{ background:#e74c3c; }}
  .q-topic   {{ background:#e8ecf0; color:#16213e; border-radius:4px;
                padding:2px 8px; font-size:.85em; }}
  .q-page    {{ background:#dbeafe; color:#1e40af; border-radius:4px;
                padding:2px 8px; font-size:.85em; font-weight:bold; }}
  .q-text    {{ font-size:1.05em; font-weight:500; margin:6px 0; }}
  .q-meta    {{ font-size:.85em; color:#555; margin-bottom:10px; }}
  .result-table {{ width:100%; border-collapse:collapse; font-size:.82em; }}
  .result-table th {{ background:#f0f4f8; color:#333; padding:6px 8px;
                      text-align:left; white-space:nowrap; }}
  .result-table td {{ padding:5px 8px; border-bottom:1px solid #f0f4f8;
                      vertical-align:top; }}
  .result-table .text-cell {{ max-width:400px; word-break:break-word; color:#444; }}
  .expected-row {{ background:#f0fdf4; font-weight:600; }}
  footer {{ margin-top:40px; text-align:center; color:#aaa; font-size:.8em; }}
</style>
</head>
<body>
<h1>RAG Retrieval Evaluation Report</h1>
<div class="meta">
  Run ID: <code>{RUN_ID}</code> &nbsp;·&nbsp;
  Timestamp: {run_ts} &nbsp;·&nbsp;
  Pages: {PAGES} &nbsp;·&nbsp;
  Embed model: {EMBED_MODEL} &nbsp;·&nbsp;
  Top-K: {K}
</div>

<div class="scorebox">Score: {hits}/{len(QUESTIONS)} &nbsp; ({score_pct}%)</div>

<h2>Summary by Topic</h2>
<div class="summary-grid">
  <div class="summary-box">
    <table class="summary-table">
      <thead><tr><th>Topic</th><th>Hit Rate</th></tr></thead>
      <tbody>{topic_rows}</tbody>
    </table>
  </div>
  <div class="summary-box">
    <table class="summary-table">
      <thead><tr><th>Page</th><th>Hit Rate</th></tr></thead>
      <tbody>{page_rows}</tbody>
    </table>
  </div>
</div>

<h2>Per-Question Results (top-{K} retrieved chunks)</h2>
<p><span class="badge hit">HIT</span> = expected chunk appeared in top-{K} &nbsp;
   <span class="badge miss">MISS</span> = expected chunk not in top-{K} &nbsp;
   <span style="background:#f0fdf4;padding:2px 6px;border-radius:3px;">highlighted row</span> = expected match</p>
{detail_html}

<footer>
  Generated by run_rag_eval.py · {run_ts}<br>
  DB: {DB_PATH}
</footer>
</body>
</html>
"""

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(html_out)

print(f"Report saved: {REPORT_PATH}")
print("\nDone.")
