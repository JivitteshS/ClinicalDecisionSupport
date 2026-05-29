"""
Embeddings abstraction — supports both local (sentence-transformers) and
cloud (OpenAI) embedding models.

Selected via EMBEDDING_PROVIDER env var:
  - "local"  → sentence-transformers (offline, free, 22 MB, recommended)
  - "openai" → text-embedding-ada-002 (cloud, requires API key + internet)

⚠ NOTE: Choosing "openai" breaks the offline-first design of this project.
        Only use it for benchmarking or if you have a specific reason.
"""
import logging
import os
from typing import Protocol

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    dimension: int
    def encode(self, texts: list[str]) -> list[list[float]]: ...


# ── Local backend ──────────────────────────────────────────────────────────────

class LocalEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        logger.info("Loading local embedder: %s", model_name)
        self._model = SentenceTransformer(model_name)
        self.dimension = self._model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        embeddings = self._model.encode(
            texts, show_progress_bar=True, normalize_embeddings=True
        )
        return embeddings.tolist()


# ── OpenAI backend ─────────────────────────────────────────────────────────────

class OpenAIEmbedder:
    """
    OpenAI embedding wrapper.
    Default model: text-embedding-ada-002 (1536 dims, $0.10 / 1M tokens).
    """

    # ada-002 has a hard limit of 8191 tokens per input;
    # batching is recommended for throughput.
    BATCH_SIZE = 100

    def __init__(self, model_name: str = "text-embedding-ada-002"):
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY env var not set. Either set it or switch to "
                "EMBEDDING_PROVIDER=local."
            )
        logger.info("Using OpenAI embedder: %s", model_name)
        self._client = OpenAI(api_key=api_key)
        self._model = model_name
        # ada-002 produces 1536-dim vectors
        self.dimension = 1536 if "ada-002" in model_name else 3072

    def encode(self, texts: list[str]) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH_SIZE):
            batch = texts[i : i + self.BATCH_SIZE]
            logger.info("Embedding batch %d/%d (%d items)",
                        i // self.BATCH_SIZE + 1,
                        (len(texts) + self.BATCH_SIZE - 1) // self.BATCH_SIZE,
                        len(batch))
            resp = self._client.embeddings.create(model=self._model, input=batch)
            all_embeddings.extend([item.embedding for item in resp.data])
        return all_embeddings


# ── Factory ────────────────────────────────────────────────────────────────────

_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    """Return the configured embedder (cached)."""
    global _embedder
    if _embedder is not None:
        return _embedder

    provider = os.getenv("EMBEDDING_PROVIDER", "local").lower()

    if provider == "openai":
        model = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
        _embedder = OpenAIEmbedder(model)
    elif provider == "local":
        model = os.getenv("EMBEDDING_MODEL",
                          "sentence-transformers/all-MiniLM-L6-v2")
        _embedder = LocalEmbedder(model)
    else:
        raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider}")

    return _embedder
