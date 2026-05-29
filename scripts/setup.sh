#!/usr/bin/env bash
# ── Clinical Decision Support — one-time setup ────────────────────────────────
# Run from the project root: bash scripts/setup.sh
set -euo pipefail

echo "========================================"
echo " Clinical Decision Support — Setup"
echo "========================================"

# ── 1. Python virtual environment ─────────────────────────────────────────────
echo ""
echo "[1/5] Creating Python virtual environment …"
python -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate || source .venv/Scripts/activate   # Windows compat

# ── 2. Backend dependencies ────────────────────────────────────────────────────
echo ""
echo "[2/5] Installing backend dependencies …"
pip install --upgrade pip
pip install -r backend/requirements.txt

# ── 3. Eval dependencies ───────────────────────────────────────────────────────
echo ""
echo "[3/5] Installing eval dependencies …"
pip install -r eval/requirements.txt

# ── 4. Download base model ────────────────────────────────────────────────────
echo ""
echo "[4/5] Downloading quantised Llama 3.2 3B model …"
bash scripts/download_model.sh

# ── 5. Directory hygiene ──────────────────────────────────────────────────────
echo ""
echo "[5/5] Creating data directories …"
mkdir -p data/raw data/processed data/vectorstore models

echo ""
echo "========================================"
echo " Setup complete!"
echo ""
echo " Next steps:"
echo "   1. Place PDFs in data/raw/"
echo "      e.g. WHO Essential Medicines List, BNF drug reference"
echo ""
echo "   2. Ingest documents:"
echo "      python -m backend.rag.ingest --source data/raw/"
echo ""
echo "   3. Start the API server:"
echo "      python -m backend.main"
echo ""
echo "   4. Open the mobile app and set the server URL in Settings."
echo "========================================"
