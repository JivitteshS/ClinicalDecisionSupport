"""
Full extraction pipeline for imci-chart-booklet.pdf.
Extracts all pages NOT already in data/all_extracted/, saves results there.
Pages already done (5-15, 17) are skipped via FORCE=False.
"""
import os, json, time, re, base64
import fitz
from io import BytesIO
from openai import AzureOpenAI

# ── Config (credentials via env / .env; never commit) ──────────────────────
AZURE_OPENAI_ENDPOINT    = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY     = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_DEPLOYMENT_NAME    = os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-5-mini")

if not (AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY):
    raise SystemExit("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY env vars (or load from .env)")

PDF_PATH   = r"D:\ClinicalDecisionSupport\data\raw\data\imci-chart-booklet.pdf"
CLASS_FILE = r"D:\ClinicalDecisionSupport\data\page_classification.json"
OUT_DIR    = r"D:\ClinicalDecisionSupport\data\all_extracted"
XREF_FILE  = r"D:\ClinicalDecisionSupport\data\xref_index.json"

FORCE = False   # set True to re-extract pages that already have output files

# ── Azure client ─────────────────────────────────────────────────────────────
client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)

# ── Helpers ───────────────────────────────────────────────────────────────────
def pdf_page_to_base64(pdf_path: str, page_number: int, dpi: int = 200):
    doc = fitz.open(pdf_path)
    page = doc[page_number]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat)
    img_bytes = pix.tobytes("png")
    b64 = base64.standard_b64encode(img_bytes).decode()
    doc.close()
    return b64, img_bytes


def _parse_json(raw: str) -> dict:
    s = raw.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def _vision_call(page_idx: int, prompt: str, extra_text: str = "", max_tokens: int = 8000) -> dict:
    b64, _ = pdf_page_to_base64(PDF_PATH, page_idx, dpi=260)
    content = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
        {"type": "text", "text": prompt},
    ]
    if extra_text:
        content.append({"type": "text", "text": extra_text})
    raw = client.chat.completions.create(
        model=AZURE_DEPLOYMENT_NAME,
        messages=[{"role": "user", "content": content}],
        max_completion_tokens=max_tokens,
    ).choices[0].message.content
    return _parse_json(raw)


def _vision_text_call(page_idx: int, prompt: str, max_tokens: int = 8000) -> str:
    b64, _ = pdf_page_to_base64(PDF_PATH, page_idx, dpi=260)
    raw = client.chat.completions.create(
        model=AZURE_DEPLOYMENT_NAME,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
            {"type": "text", "text": prompt},
        ]}],
        max_completion_tokens=max_tokens,
    ).choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return raw


# ── Prompts ───────────────────────────────────────────────────────────────────
EXTRACTION_PROMPT = """
You are a medical document transcription engine. The image is ONE page from a
clinical guideline booklet (WHO IMCI or similar). Pages vary widely: decision
tables, flowcharts, dosage tables, assessment checklists, counseling text,
narrative instructions, mixed layouts. Do NOT assume any fixed layout.

GOAL: Produce a faithful, loss-less, human-readable TEXT transcription of the
page (Markdown). Capture every piece of text AND express the structure and
logical relationships in words, so meaning survives without any layout/colors.

OUTPUT FORMAT: plain Markdown text only. NO JSON. No code fences. No commentary
before or after. Just the transcribed page.

CORE RULES
1. VERBATIM: copy all text exactly as printed. Never paraphrase, summarize,
   correct, translate, or drop anything — headings, footnotes, page numbers,
   asterisks, units, dosages, parentheticals, cross-references included.
2. STRUCTURE IN TEXT: mirror the page's real structure using Markdown:
   - Headings/sub-headings -> Markdown headings (#, ##, ###).
   - Real tables and dosage tables -> Markdown tables, every row/column kept
     in original order, no cells dropped.
   - Lists/checklists -> bullet or numbered lists, preserving indentation
     and nesting depth.
   - Narrative -> paragraphs in reading order.
3. DECISION LOGIC IN WORDS: for flowcharts / decision tables, do NOT just dump
   columns. Write each pathway as an explicit rule so the logic is unambiguous,
   e.g.:
     - "IF <signs/condition> THEN classify as **<CLASSIFICATION>** (<severity>).
        Treatment: <verbatim treatment lines>. Follow-up: <...>."
   Keep every branch and every condition context (e.g. "High Malaria Risk").
4. VISUAL SEMANTICS IN WORDS: state color/emphasis meaning inline, e.g.
   "(pink row — severe)", but ONLY interpret a color if the page's own legend
   defines it; otherwise just name the color literally.
5. FOOTNOTES & REFS: reproduce every footnote and asterisk note verbatim under
   a "Footnotes:" section, and keep cross-references ("see page 12") in place.
6. NO INVENTION: if text is unreadable or absent, write "[illegible]" rather
   than guessing. Never fabricate clinical content.

End with a line: "--- END OF PAGE <printed page number or 'unknown'> ---"
"""

GRAPH_SCHEMA_PROMPT = """
You extract structured decision logic from ONE page of the WHO IMCI chart
booklet. This page is a "graph" type: a LEFT box (ASSESS), an ARROW with a
classify/routing condition, and a RIGHT set of colour-coded CLASSIFY+TREAT rows.

Read the page as a clinical algorithm, not as two separate tables. The meaning
is in how the LEFT signs feed the RIGHT classifications via the arrow.

STRICT RULES
- VERBATIM text. Never paraphrase treatments, signs, classification names,
  footnotes, doses, thresholds. Keep units and asterisk markers (*, **, ***).
- Bind each RIGHT classification to the exact signs that trigger it.
- Bind each treatment line to the footnote markers printed on it.

SIGN LOGIC (important):
- A line like "Two of the following signs:", "Not enough signs ...", or
  "Any of the following:" is a QUANTIFIER, NOT a sign.
  * Put that verbatim line in "sign_quantifier".
  * "triggering_signs" must list ONLY the actual signs (exclude the quantifier).
  * sign_logic = "N_OF" with "sign_min" = the integer (e.g. 2) when it says
    "N of the following"; "ALL" if signs must co-occur ("and"); otherwise
    "ANY" (alternatives / bullets / "or"). sign_min is null unless N_OF.

TREATMENT CONDITIONS (important):
- A treatment that applies only under a printed guard (e.g. "If child has no
  other severe classification:", "If referral is not possible:") -> put that
  verbatim guard in the treatment's "condition" and the actual action in
  "text". NEVER emit a treatment whose "text" is just "OR" or just an
  "If ...:" header. Unconditional treatments have "condition": null.

- Procedures done BEFORE classifying go in pre_classification_procedures.
- Age/weight thresholds (e.g. "Fast breathing is: ...") go in measurement_rules.
- colour = the literal box colour (pink/red/yellow/green). severity_level uses
  standard IMCI meaning: pink/red -> "SEVERE" or "VERY SEVERE" (urgent
  referral), yellow -> "MODERATE" (treat at facility), green -> "MILD" (home).
- Concepts defined on other pages (e.g. "Plan C", "Any general danger sign")
  -> list in cross_references. Unreadable -> "[illegible]". No invention.

Return STRICTLY this JSON (no code fences, no commentary):

{
  "page_number": "<printed footer page number or null>",
  "section_heading": "<banner text or null>",
  "symptom_question": "<e.g. 'Does the child have diarrhoea?'>",
  "assess": {
    "ask": ["<verbatim question>"],
    "look_listen_feel": ["<verbatim item>"],
    "callouts": ["<e.g. 'CHILD MUST BE CALM'>"]
  },
  "measurement_rules": [
    {"name": "<e.g. Fast breathing>",
     "by_age": [{"age_band": "<verbatim>", "threshold": "<verbatim>"}]}
  ],
  "pre_classification_procedures": [
    {"condition": "<verbatim>", "action": "<verbatim>"}
  ],
  "classification_groups": [
    {
      "routing_condition": "<arrow label/condition>",
      "classifications": [
        {
          "color": "pink|red|yellow|green",
          "severity_level": "VERY SEVERE|SEVERE|MODERATE|MILD|null",
          "classification_name": "<verbatim>",
          "sign_quantifier": "<verbatim quantifier line, or null>",
          "sign_logic": "ANY|ALL|N_OF",
          "sign_min": "<integer if N_OF, else null>",
          "triggering_signs": ["<verbatim sign only — no quantifier line>"],
          "treatments": [
            {"text": "<verbatim action>",
             "condition": "<verbatim guard or null>",
             "footnote_refs": ["**"]}
          ],
          "follow_up": "<verbatim or null>",
          "referral_required": true
        }
      ]
    }
  ],
  "footnotes": {"*": "<verbatim>", "**": "<verbatim>"},
  "cross_references": ["<concept defined elsewhere>"]
}
"""

TABLE_SCHEMA_PROMPT = """
You extract structured data from ONE page of the WHO IMCI chart booklet that
was classified as "table" type. The page may hold one or more real tables
(schedules, lookup matrices, descriptive tables) and usually also instruction
blocks, callouts and footnotes around them.

Capture the page as DATA, preserving every row/column binding. The clinical
meaning is which value sits at which (row, column) — never flatten that away.

STRICT RULES
- VERBATIM text. Never paraphrase or summarise cells, instructions, footnotes,
  doses, ages, drug names. Keep asterisk markers (*, **, ***) inside the text.
- Every cell stays bound to BOTH its row key and its column header.
- Do not drop cells. A blank cell = "" (empty string).
- table.kind:
  * "schedule" -> the key column maps to a set of items per row
  * "matrix"   -> the row x column intersection IS a decision/value
  * "simple"   -> descriptive rows: one subject per row, several attribute cols
- Side/instruction text -> instruction_blocks (join bullet/line breaks with ' / ').
- Standalone banner rules -> callouts, verbatim.
- Footnotes -> footnotes map; keep their markers inside the cells/blocks.
- Concepts defined on other pages -> cross_references.
  Unreadable -> "[illegible]". Never invent content.

Return STRICTLY this JSON (no code fences, no commentary):

{
  "page_number": "<printed footer page number or null>",
  "section_heading": "<top banner or null>",
  "tables": [
    {
      "title": "<table title/caption or null>",
      "kind": "schedule|matrix|simple",
      "row_key": "<name of the key column>",
      "column_headers": ["<verbatim column header>"],
      "rows": [
        {
          "key": "<verbatim row key value>",
          "cells": {"<column header>": "<verbatim cell text or ''>"},
          "footnote_refs": ["***"]
        }
      ]
    }
  ],
  "instruction_blocks": [
    {"heading": "<heading or null>",
     "text": "<verbatim, line/bullet breaks joined with ' / '>",
     "footnote_refs": []}
  ],
  "callouts": ["<verbatim banner / standalone rule>"],
  "footnotes": {"*": "<verbatim>", "**": "<verbatim>", "***": "<verbatim>"},
  "cross_references": ["<concept defined elsewhere>"]
}
"""

OUTLIER_SCHEMA_PROMPT = """
You process ONE page from the WHO IMCI chart booklet that was classified as an
outlier: "table_of_contents" or "other" (cover, blank, index, unclassifiable,
mixed). These are low-stakes / non-clinical. Goal: lose no text, structure a
contents list if present, and flag whether it belongs in a clinical search index.

RULES
- VERBATIM. Never paraphrase. Capture ALL text in "verbatim_text".
- If it is a contents / index / chart-index page: page_kind="table_of_contents"
  and fill "toc_entries" with every listed item and its page number.
- Cover / blank / decorative -> page_kind cover|blank; set include_in_rag=false.
- "mixed"/"other" -> capture verbatim_text; include_in_rag only if it carries
  standalone useful info.
- If the page actually contains substantive CLINICAL content set
  "possible_misclassification": true (still fill verbatim_text).
- No invention. Unreadable -> "[illegible]".

Return STRICTLY this JSON (no code fences, no commentary):

{
  "page_number": "<printed footer page number or null>",
  "page_kind": "table_of_contents|cover|blank|mixed|other",
  "title": "<main heading or null>",
  "headings": ["<verbatim heading>"],
  "toc_entries": [ {"title": "<verbatim entry>", "page_number": "<as printed or null>"} ],
  "verbatim_text": "<the ENTIRE page text, reading order, nothing omitted>",
  "summary": "<one line: what this page is>",
  "include_in_rag": true,
  "possible_misclassification": false,
  "notes": "<ambiguities or null>"
}
"""

# ── Graph extractor ───────────────────────────────────────────────────────────
_COLOR_TIER  = {"pink": "SEVERE", "red": "SEVERE", "yellow": "MODERATE", "green": "MILD"}
_SEV_ACTION  = {"VERY SEVERE": "urgent referral", "SEVERE": "urgent referral",
                "MODERATE": "treat at facility", "MILD": "home care"}
_QUANT_LEAK  = re.compile(r"^\s*(two|three|four|2|3|4|not enough|any of|all of)\b.*following", re.I)


def extract_graph(page_idx):
    return _vision_call(page_idx, GRAPH_SCHEMA_PROMPT)


def validate_graph(obj):
    issues = []
    fns = obj.get("footnotes") or {}
    groups = obj.get("classification_groups") or []
    if not groups:
        issues.append("no classification_groups found")
    for gi, g in enumerate(groups):
        cls = g.get("classifications") or []
        if not cls:
            issues.append(f"group[{gi}] has no classifications")
        for ci, c in enumerate(cls):
            tag = f"group[{gi}].class[{ci}] '{c.get('classification_name')}'"
            signs = c.get("triggering_signs") or []
            if not signs:
                issues.append(f"{tag}: no triggering_signs")
            if not c.get("treatments"):
                issues.append(f"{tag}: no treatments")
            col = (c.get("color") or "").lower()
            if col not in _COLOR_TIER:
                issues.append(f"{tag}: color '{c.get('color')}' not pink/red/yellow/green")
            else:
                sev = (c.get("severity_level") or "").upper()
                if sev and _COLOR_TIER[col] not in sev:
                    issues.append(f"{tag}: color '{col}' but severity '{sev}'")
            if (c.get("sign_logic") or "").upper() == "N_OF" and not isinstance(c.get("sign_min"), int):
                issues.append(f"{tag}: sign_logic N_OF but sign_min not int")
            for s in signs:
                if _QUANT_LEAK.match(str(s)):
                    issues.append(f"{tag}: quantifier leaked into triggering_signs: '{s}'")
            for t in c.get("treatments") or []:
                txt = (t.get("text") or "").strip()
                if txt.upper() == "OR" or (txt.lower().startswith("if ") and txt.endswith(":")):
                    issues.append(f"{tag}: '{txt}' should be treatment.condition not text")
                for fr in t.get("footnote_refs") or []:
                    if fr not in fns:
                        issues.append(f"{tag}: footnote '{fr}' not in map")
    return issues


def repair_graph(page_idx, obj, issues):
    extra = (
        "Here is the extracted JSON from a first pass:\n\n"
        + json.dumps(obj, ensure_ascii=False, indent=2)
        + "\n\nDeterministic validation flagged these problems:\n- "
        + "\n- ".join(issues)
        + "\n\nLook at the image again. Fix ONLY genuine problems. Return the COMPLETE corrected JSON."
    )
    return _vision_call(page_idx, GRAPH_SCHEMA_PROMPT, extra_text=extra)


def _sign_clause(c):
    signs = "; ".join(c.get("triggering_signs") or [])
    q = c.get("sign_quantifier")
    logic = (c.get("sign_logic") or "ANY").upper()
    n = c.get("sign_min")
    if q:
        return f"{q.rstrip(':')}: {signs}"
    if logic == "N_OF" and isinstance(n, int):
        return f"{n} of the following: {signs}"
    if logic == "ALL":
        return f"all of: {signs}"
    return f"any of: {signs}"


def render_graph_passages(obj):
    fns = obj.get("footnotes") or {}
    sym = obj.get("symptom_question") or ""
    sec = obj.get("section_heading")
    assess = obj.get("assess") or {}
    ask = "; ".join(assess.get("ask") or [])
    llf = "; ".join(assess.get("look_listen_feel") or [])
    callouts = "; ".join(assess.get("callouts") or [])
    rules = []
    for r in obj.get("measurement_rules") or []:
        bands = ", ".join(f"{b.get('age_band')}: {b.get('threshold')}" for b in r.get("by_age") or [])
        rules.append(f"{r.get('name')} ({bands})")
    rules_txt = "; ".join(rules)
    procs = "; ".join(f"If {p.get('condition')}: {p.get('action')}"
                      for p in obj.get("pre_classification_procedures") or [])
    xrefs = "; ".join(obj.get("cross_references") or [])
    passages = []
    for g in obj.get("classification_groups") or []:
        routing = g.get("routing_condition") or ""
        for c in g.get("classifications") or []:
            sev = (c.get("severity_level") or "").upper()
            action = _SEV_ACTION.get(sev)
            sev_phrase = " — ".join(x for x in [sev, action] if x)
            tx_lines = []
            for t in c.get("treatments") or []:
                line = t.get("text", "")
                guard = t.get("condition")
                if guard:
                    line = f"[{guard.rstrip(':')}] {line}"
                for fr in t.get("footnote_refs") or []:
                    if fr in fns:
                        line += f" ({fr} {fns[fr]})"
                tx_lines.append(line)
            parts = []
            if sec:
                parts.append(f"[{sec}]")
            parts.append(f"Symptom: {sym}")
            if routing:
                parts.append(f"Routing condition: {routing}.")
            if ask:
                parts.append(f"Ask: {ask}.")
            if llf:
                parts.append(f"Look/listen/feel: {llf}.")
            if callouts:
                parts.append(f"Note: {callouts}.")
            if rules_txt:
                parts.append(f"Thresholds: {rules_txt}.")
            if procs:
                parts.append(f"Before classifying: {procs}.")
            parts.append(
                f"CLASSIFY as {c.get('classification_name')}"
                + (f" ({sev_phrase})" if sev_phrase else "")
                + f" if {_sign_clause(c)}."
            )
            parts.append("Treatment: " + " | ".join(tx_lines))
            if c.get("follow_up"):
                parts.append(f"Follow-up: {c['follow_up']}.")
            if c.get("referral_required") is not None:
                parts.append(f"Referral required: {'yes' if c['referral_required'] else 'no'}.")
            if xrefs:
                parts.append(f"Defined elsewhere: {xrefs}.")
            passages.append(" ".join(parts))
    return passages


# ── Table extractor ───────────────────────────────────────────────────────────
_FN_TOKEN = re.compile(r"\*{1,4}")


def extract_table(page_idx):
    return _vision_call(page_idx, TABLE_SCHEMA_PROMPT)


def _inline_footnotes(text, fns):
    seen = []
    for tok in _FN_TOKEN.findall(text or ""):
        if tok in fns and tok not in seen:
            seen.append(tok)
    for tok in seen:
        text += f" ({tok} {fns[tok]})"
    return text


def validate_table(obj):
    issues = []
    fns = obj.get("footnotes") or {}
    tables = obj.get("tables") or []
    blocks = obj.get("instruction_blocks") or []
    if not tables and not blocks and not (obj.get("callouts") or []):
        issues.append("page produced no tables, instruction_blocks or callouts")
    for ti, t in enumerate(tables):
        tag = f"table[{ti}] '{t.get('title')}'"
        kind = t.get("kind")
        if kind not in {"schedule", "matrix", "simple"}:
            issues.append(f"{tag}: kind '{kind}' invalid")
        cols = t.get("column_headers") or []
        if kind in {"matrix", "simple"} and not cols:
            issues.append(f"{tag}: no column_headers")
        rows = t.get("rows") or []
        if not rows:
            issues.append(f"{tag}: no rows")
        keys = set()
        for ri, r in enumerate(rows):
            k = r.get("key")
            if not k:
                issues.append(f"{tag} row[{ri}]: missing key")
            if k in keys:
                issues.append(f"{tag}: duplicate row key '{k}'")
            keys.add(k)
            cells = r.get("cells") or {}
            if kind in {"matrix", "simple"}:
                for h in cols:
                    if h not in cells:
                        issues.append(f"{tag} row '{k}': missing cell for col '{h}'")
            for fr in r.get("footnote_refs") or []:
                if fr not in fns:
                    issues.append(f"{tag} row '{k}': footnote '{fr}' not in map")
    return issues


def repair_table(page_idx, obj, issues):
    extra = (
        "Here is the extracted JSON from a first pass:\n\n"
        + json.dumps(obj, ensure_ascii=False, indent=2)
        + "\n\nDeterministic validation flagged these problems:\n- "
        + "\n- ".join(issues)
        + "\n\nLook at the image again. Fix ONLY genuine problems. Return the COMPLETE corrected JSON."
    )
    return _vision_call(page_idx, TABLE_SCHEMA_PROMPT, extra_text=extra)


def render_table_passages(obj):
    fns = obj.get("footnotes") or {}
    sec = obj.get("section_heading")
    prefix = f"[{sec}] " if sec else ""
    xrefs = "; ".join(obj.get("cross_references") or [])
    out = []
    for t in obj.get("tables") or []:
        title = t.get("title") or ""
        kind = t.get("kind")
        rk = t.get("row_key") or "row"
        cols = t.get("column_headers") or []
        for r in t.get("rows") or []:
            k = r.get("key", "")
            cells = r.get("cells") or {}
            if kind == "matrix":
                for h in cols:
                    val = cells.get(h, "")
                    if val == "":
                        continue
                    p = f"{prefix}{title}. For {rk} = {k}, when {h}: {val}"
                    out.append(_inline_footnotes(p, fns).strip())
            else:
                if cols:
                    joined = "; ".join(f"{h}: {cells.get(h, '')}" for h in cols)
                else:
                    joined = "; ".join(f"{kk}: {vv}" for kk, vv in cells.items())
                p = f"{prefix}{title}. {rk} {k}: {joined}"
                out.append(_inline_footnotes(p, fns).strip())
    for b in obj.get("instruction_blocks") or []:
        head = b.get("heading")
        p = f"{prefix}{(head + ': ') if head else ''}{b.get('text', '')}"
        out.append(_inline_footnotes(p, fns).strip())
    for c in obj.get("callouts") or []:
        out.append(f"{prefix}{c}".strip())
    if xrefs:
        out.append(f"{prefix}Defined elsewhere: {xrefs}.")
    return out


# ── Outlier extractor ─────────────────────────────────────────────────────────
def extract_outlier(page_idx):
    return _vision_call(page_idx, OUTLIER_SCHEMA_PROMPT)


def validate_outlier(obj):
    issues = []
    pk = obj.get("page_kind")
    if pk not in {"table_of_contents", "cover", "blank", "mixed", "other"}:
        issues.append(f"page_kind '{pk}' invalid")
    if pk == "table_of_contents" and not (obj.get("toc_entries") or []):
        issues.append("table_of_contents but no toc_entries")
    if pk != "blank" and not (obj.get("verbatim_text") or "").strip():
        issues.append("empty verbatim_text on non-blank page")
    if obj.get("possible_misclassification"):
        issues.append("possible_misclassification=True — review classifier label")
    return issues


def render_outlier_passages(obj):
    if obj.get("page_kind") == "table_of_contents":
        return []
    if obj.get("include_in_rag") or obj.get("possible_misclassification"):
        t = (obj.get("verbatim_text") or "").strip()
        return [t] if t else []
    return []


def extract_text(page_idx):
    return _vision_text_call(page_idx, EXTRACTION_PROMPT)


# ── Router ────────────────────────────────────────────────────────────────────
def _normalize_type(raw_type):
    """Handle malformed type values (e.g. JSON string from page 71)."""
    if not raw_type:
        return None
    if isinstance(raw_type, str) and raw_type.startswith("{"):
        try:
            parsed = json.loads(raw_type)
            return parsed.get("class") or parsed.get("type") or "text"
        except Exception:
            pass
    return raw_type


def _route(ptype, idx):
    if ptype == "graph":
        o = extract_graph(idx); iss = validate_graph(o)
        if iss:
            o = repair_graph(idx, o, iss); iss = validate_graph(o)
        return o, render_graph_passages(o), iss
    if ptype == "table":
        o = extract_table(idx); iss = validate_table(o)
        if iss:
            o = repair_table(idx, o, iss); iss = validate_table(o)
        return o, render_table_passages(o), iss
    if ptype in ("table_of_contents", "other"):
        o = extract_outlier(idx); iss = validate_outlier(o)
        return o, render_outlier_passages(o), iss
    if ptype == "text":
        md = extract_text(idx)
        return {"type": "text", "markdown": md}, [md], []
    return {"type": ptype, "error": "no handler"}, [], [f"no handler for type '{ptype}'"]


# ── Pipeline ──────────────────────────────────────────────────────────────────
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(CLASS_FILE, encoding="utf-8") as f:
        catalog = json.load(f)

    # Load existing manifest if present (for crash-resume)
    manifest_path = os.path.join(OUT_DIR, "_manifest.json")
    manifest = []

    xref = []
    if os.path.exists(XREF_FILE):
        with open(XREF_FILE, encoding="utf-8") as f:
            xref = json.load(f)

    processed = 0
    total = len(catalog)

    for rec in catalog:
        page_no = rec["page_no"]
        raw_type = rec.get("type")
        ptype = _normalize_type(raw_type)
        base = os.path.join(OUT_DIR, f"page_{page_no:03d}")

        if ptype is None:
            status = "skipped: unclassified"
        elif os.path.exists(base + ".json") and not FORCE:
            status = "skipped: already done"
        else:
            try:
                obj, passages, issues = _route(ptype, page_no - 1)
                obj.setdefault("type", ptype)
                obj["_meta"] = {"page_no": page_no, "type": ptype,
                                "issues": issues, "passages": len(passages)}
                with open(base + ".json", "w", encoding="utf-8") as f:
                    json.dump(obj, f, indent=2, ensure_ascii=False)
                with open(base + ".md", "w", encoding="utf-8") as f:
                    f.write("\n\n---\n\n".join(passages))
                if ptype == "table_of_contents":
                    for e in obj.get("toc_entries") or []:
                        if not any(x.get("title") == e.get("title") and
                                   x.get("source_page") == page_no for x in xref):
                            xref.append({**e, "source_page": page_no})
                processed += 1
                status = f"ok ({len(passages)} passages" + (f", {len(issues)} issues)" if issues else ")")
            except Exception as e:
                status = f"ERROR {type(e).__name__}: {e}"

        manifest.append({"page_no": page_no, "type": ptype, "status": status})
        print(f"page {page_no:>3}/{total} [{ptype}]: {status}", flush=True)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        if status.startswith("ok"):
            time.sleep(1)

    if xref:
        with open(XREF_FILE, "w", encoding="utf-8") as f:
            json.dump(xref, f, indent=2, ensure_ascii=False)

    from collections import Counter
    print("\n================ SUMMARY ================")
    ok_count = sum(1 for m in manifest if m["status"].startswith("ok"))
    skip_count = sum(1 for m in manifest if m["status"].startswith("skipped"))
    err_count  = sum(1 for m in manifest if m["status"].startswith("ERROR"))
    print(f"ok: {ok_count}  |  skipped: {skip_count}  |  errors: {err_count}")
    print(f"outputs: {OUT_DIR}/page_XXX.json + .md")
    print(f"manifest: {manifest_path}")
    if xref:
        print(f"xref: {XREF_FILE} ({len(xref)} entries)")


if __name__ == "__main__":
    main()
