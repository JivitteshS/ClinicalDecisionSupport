"""
Central configuration for the Clinical Decision Support backend.
Edit these values to point to your local model / vector store.
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
STORE_DIR  = DATA_DIR / "vectorstore"

# ── Model ──────────────────────────────────────────────────────────────────────
# Path to a GGUF quantised model file (Q4_K_M recommended for 8 GB RAM)
MODEL_PATH: str = os.getenv(
    "MODEL_PATH",
    str(MODEL_DIR / "llama-3.2-3b-medical-q4_k_m.gguf"),
)
# Number of CPU threads for llama-cpp-python
N_THREADS: int = int(os.getenv("N_THREADS", "4"))
# GPU layers to offload (0 = pure CPU; set higher if you have a GPU)
N_GPU_LAYERS: int = int(os.getenv("N_GPU_LAYERS", "0"))
# Context window size
N_CTX: int = int(os.getenv("N_CTX", "4096"))
# Max tokens to generate
MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "512"))
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.1"))  # low = factual

# ── RAG ────────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
# How many document chunks to retrieve per query
TOP_K: int = int(os.getenv("TOP_K", "4"))
# Chunk size in tokens (approx characters / 4)
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "400"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "80"))

# ── API ────────────────────────────────────────────────────────────────────────
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
CORS_ORIGINS: list[str] = ["*"]          # lock down in production

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
