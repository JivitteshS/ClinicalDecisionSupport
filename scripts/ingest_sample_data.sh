#!/usr/bin/env bash
# Downloads free, publicly available medical reference documents and ingests them.
# Run after setup.sh
set -euo pipefail

source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

echo "=== Downloading sample medical reference documents ==="

# 1. WHO Model Formulary (public domain)
echo "[1/3] WHO Model Formulary summary …"
python - <<'EOF'
import urllib.request, pathlib
url  = "https://apps.who.int/iris/bitstream/handle/10665/44053/9789241547659_eng.pdf"
dest = pathlib.Path("data/raw/who_model_formulary.pdf")
if not dest.exists():
    print(f"  Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved to {dest}")
else:
    print("  Already exists — skipping.")
EOF

# 2. WHO Essential Medicines List (22nd edition, 2021)
echo "[2/3] WHO Essential Medicines List …"
python - <<'EOF'
import urllib.request, pathlib
url  = "https://apps.who.int/iris/bitstream/handle/10665/345533/WHO-MHP-HPS-EML-2021.02-eng.pdf"
dest = pathlib.Path("data/raw/who_essential_medicines_2021.pdf")
if not dest.exists():
    print(f"  Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  Saved to {dest}")
else:
    print("  Already exists — skipping.")
EOF

# 3. Write a small custom Q&A seed file
echo "[3/3] Creating seed clinical Q&A text file …"
cat > "$RAW_DIR/clinical_qa_seed.txt" << 'CONTENT'
PEDIATRIC DOSING REFERENCE

Amoxicillin (oral):
- Standard dose: 25–50 mg/kg/day in 2–3 divided doses
- Severe infection: 80–90 mg/kg/day
- Max single dose: 500 mg
- Duration: 5–7 days for most infections; 10 days for strep pharyngitis

Paracetamol (acetaminophen):
- Dose: 10–15 mg/kg every 4–6 hours
- Max daily: 60 mg/kg/day (not exceeding 4 g/day in adults)
- Route: oral or rectal

SEPSIS vs DEHYDRATION

Sepsis warning signs (SIRS + suspected infection):
- Temperature > 38°C or < 36°C
- Heart rate > 90 bpm (adults), age-adjusted in children
- Respiratory rate > 20 breaths/min
- Altered mental status
- Poor perfusion (mottled skin, prolonged capillary refill > 2 s)
- Hypotension (late sign — indicates septic shock)

Dehydration signs:
- Mild: thirst, slightly dry mucous membranes, decreased urine output
- Moderate: sunken eyes, reduced skin turgor, tachycardia
- Severe: very sunken eyes, lethargy/unconsciousness, unable to drink

MALARIA IN PREGNANCY
- Artemether-lumefantrine: SAFE in 2nd and 3rd trimester
- Quinine + clindamycin: preferred in 1st trimester
- Artesunate IV: treatment of choice for severe malaria (all trimesters)
- Chloroquine: for P. vivax / P. ovale in non-resistant areas only

ORAL REHYDRATION SOLUTION (ORS) — home recipe
- 1 litre clean water
- 6 level teaspoons sugar
- 0.5 teaspoon salt
- Give 50–100 mL/kg over 4 hours for mild-moderate dehydration
CONTENT

echo ""
echo "Ingesting documents into vector store …"
python -m backend.rag.ingest --source data/raw/

echo ""
echo "=== Ingestion complete! Vector store ready at data/vectorstore/ ==="
