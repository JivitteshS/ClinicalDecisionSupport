"""
Clinical Decision Support — Streamlit PC frontend.

Mimics the mobile app layout in a browser window.
Run:  streamlit run frontend/app.py
      (from D:\\ClinicalDecisionSupport with the venv active)

Expects the FastAPI backend to be running at API_BASE (default localhost:8000).
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clinical Decision Support",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Mobile-like styling ───────────────────────────────────────────────────────
st.markdown("""
<style>
  /* narrow centered column to simulate a phone screen */
  .main .block-container {
    max-width: 460px;
    margin: 0 auto;
    padding-top: 0.5rem;
    padding-bottom: 3rem;
  }
  /* header */
  .cds-header       { text-align:center; padding:1rem 0 0.25rem; }
  .cds-header h1    { font-size:1.35rem; color:#1e3a5f; margin:0; font-weight:800; }
  .cds-header p     { font-size:0.78rem; color:#6b7280; margin:0.15rem 0 0; }
  /* answer card */
  .cds-card         { background:#fff; border-radius:14px; padding:1rem 1.1rem;
                      margin-top:1rem; box-shadow:0 2px 12px rgba(0,0,0,.09); }
  .cds-label        { font-size:.68rem; font-weight:700; color:#6b7280;
                      text-transform:uppercase; letter-spacing:.06em; margin-bottom:.15rem; }
  .cds-value        { font-size:.9rem; color:#111; line-height:1.45; margin-bottom:.75rem; }
  .cds-class-severe { font-size:1rem; font-weight:800; color:#dc2626; }
  .cds-class-warn   { font-size:1rem; font-weight:800; color:#d97706; }
  .cds-class-ok     { font-size:1rem; font-weight:800; color:#16a34a; }
  .cds-latency      { font-size:.7rem; color:#9ca3af; text-align:right; margin-top:.5rem; }
  /* passage chips */
  .cds-passage      { background:#f0f6ff; border-left:3px solid #93c5fd;
                      border-radius:6px; padding:7px 10px; margin:4px 0;
                      font-size:.78rem; color:#374151; line-height:1.4; }
  .cds-passage b    { color:#1e3a5f; }
  /* disclaimer */
  .cds-disclaimer   { background:#fff8e1; border-radius:6px; padding:7px 10px;
                      margin-top:.8rem; font-size:.75rem; color:#92400e; }
  /* hide streamlit default top padding */
  header[data-testid="stHeader"] { display:none; }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="cds-header">
  <h1>🏥 Clinical Decision Support</h1>
  <p>IMCI · Evidence-based · Phase 1</p>
</div>
""", unsafe_allow_html=True)

# ── Fetch suggested questions (cached) ───────────────────────────────────────
@st.cache_data(ttl=120)
def _get_suggestions() -> list[str]:
    try:
        r = requests.get(f"{API_BASE}/suggestions", timeout=3)
        return r.json().get("questions", [])
    except Exception:
        return []

suggestions = _get_suggestions()

# ── Quick-prompt buttons ──────────────────────────────────────────────────────
if suggestions:
    st.markdown("**Common queries**")
    # render in 2-column grid, max 6 buttons
    pairs = [suggestions[i:i+2] for i in range(0, min(len(suggestions), 6), 2)]
    for pair in pairs:
        cols = st.columns(len(pair))
        for col, q in zip(cols, pair):
            label = q[:52] + "…" if len(q) > 52 else q
            if col.button(label, key=f"btn_{q[:30]}", use_container_width=True):
                st.session_state["_pending"] = q

# ── Text input ────────────────────────────────────────────────────────────────
prefill = st.session_state.pop("_pending", "")
question = st.text_area(
    label="question_input",
    value=prefill,
    placeholder="Ask a clinical question … e.g. 'A 9-month-old has stridor'",
    height=80,
    label_visibility="collapsed",
)
ask_clicked = st.button("🔍  Ask", type="primary", use_container_width=True)

# ── Run pipeline ──────────────────────────────────────────────────────────────
def _severity_css(classification: str) -> str:
    c = classification.upper()
    if "SEVERE" in c or "VERY SEVERE" in c:
        return "cds-class-severe"
    if "SOME" in c or "PNEUMONIA" in c or "PERSISTENT" in c or "DYSENTERY" in c:
        return "cds-class-warn"
    return "cds-class-ok"

if ask_clicked:
    q = question.strip()
    if not q:
        st.warning("Please enter a question.")
    else:
        with st.spinner("Thinking …"):
            try:
                resp = requests.post(
                    f"{API_BASE}/ask",
                    json={"question": q},
                    timeout=90,
                )
                resp.raise_for_status()
                d = resp.json()

                css_class = _severity_css(d.get("classification", ""))

                # ── Answer card ───────────────────────────────────────────────
                st.markdown(f"""
<div class="cds-card">
  <div class="cds-label">Classification</div>
  <div class="{css_class}">{d['classification'] or '—'}</div>

  <div style="margin-top:.75rem">
    <div class="cds-label">Key Signs</div>
    <div class="cds-value">{d['key_signs'] or '—'}</div>
  </div>

  <div>
    <div class="cds-label">Action</div>
    <div class="cds-value">{d['action'] or '—'}</div>
  </div>

  <div>
    <div class="cds-label">Citation</div>
    <div class="cds-value">{d['citation'] or '—'}</div>
  </div>

  <div class="cds-disclaimer">
    ⚠ For clinical decision support only. Always verify with a clinician.
  </div>
  <div class="cds-latency">⏱ {d['latency_s']}s &nbsp;·&nbsp; {len(d['passages'])} passages</div>
</div>
""", unsafe_allow_html=True)

                # ── Retrieved passages (expandable) ───────────────────────────
                with st.expander(f"Retrieved passages ({len(d['passages'])})"):
                    for i, p in enumerate(d["passages"], 1):
                        cls  = p.get("classification") or "—"
                        text = p["text"][:320] + ("…" if len(p["text"]) > 320 else "")
                        st.markdown(f"""
<div class="cds-passage">
  <b>[{i}] p{p['page']} — {cls}</b> &nbsp; rerank {p['rerank_score']:.2f}<br>
  {text}
</div>
""", unsafe_allow_html=True)

            except requests.exceptions.ConnectionError:
                st.error(
                    "❌ **Cannot reach backend.**\n\n"
                    "Make sure it is running in another terminal:\n\n"
                    "```\n"
                    "cd D:\\ClinicalDecisionSupport\n"
                    "clinical-support\\Scripts\\python -m uvicorn backend.api:app --reload\n"
                    "```"
                )
            except requests.exceptions.HTTPError as e:
                st.error(f"Backend error {e.response.status_code}: {e.response.text[:300]}")
            except Exception as e:
                st.error(f"Unexpected error: {e}")
