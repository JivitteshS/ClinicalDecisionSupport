#!/usr/bin/env bash
# Downloads a quantised Llama 3.2 3B GGUF model from HuggingFace.
# After fine-tuning, replace this file with your own GGUF export.
set -euo pipefail

MODEL_DIR="models"
mkdir -p "$MODEL_DIR"

# Llama 3.2 3B Instruct — Q4_K_M quantisation (≈2 GB, good quality/speed trade-off)
HF_REPO="bartowski/Llama-3.2-3B-Instruct-GGUF"
MODEL_FILE="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
TARGET="$MODEL_DIR/llama-3.2-3b-q4_k_m.gguf"

if [ -f "$TARGET" ]; then
  echo "Model already downloaded at $TARGET — skipping."
  exit 0
fi

echo "Downloading $MODEL_FILE from $HF_REPO …"
echo "(~2 GB — this may take a few minutes)"

# Try huggingface-hub CLI first, fall back to wget
if python -c "import huggingface_hub" 2>/dev/null; then
  python - <<EOF
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    repo_id   = "$HF_REPO",
    filename  = "$MODEL_FILE",
    local_dir = "$MODEL_DIR",
)
print(f"Downloaded to: {path}")
EOF
else
  wget -O "$TARGET" \
    "https://huggingface.co/$HF_REPO/resolve/main/$MODEL_FILE"
fi

echo "Model saved to $TARGET"
echo ""
echo "NOTE: After fine-tuning, update MODEL_PATH in backend/config.py to point"
echo "      to your fine-tuned GGUF (models/llama-3.2-3b-medical-q4_k_m.gguf)."
