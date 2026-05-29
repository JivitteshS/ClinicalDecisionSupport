"""
Thin wrapper around llama-cpp-python for on-device / local-network inference.

Loads the GGUF model once at startup and exposes a generate() method.
Thread-safe via a simple lock so FastAPI can handle concurrent requests.
"""
import threading
import logging
from typing import Optional

from llama_cpp import Llama

from backend.config import (
    MODEL_PATH, N_THREADS, N_GPU_LAYERS,
    N_CTX, MAX_TOKENS, TEMPERATURE,
)

logger = logging.getLogger(__name__)

# System prompt — keeps answers clinical and evidence-based
SYSTEM_PROMPT = """You are a clinical decision support assistant designed for
healthcare workers in low-resource settings. You provide concise, evidence-based
answers about medications, dosing, symptoms, and triage. Always recommend
escalation to a physician when in doubt. Do not provide definitive diagnoses.
Base your answers only on the context provided and your medical training data."""


class LocalLLM:
    """Singleton wrapper around llama-cpp Llama."""

    _instance: Optional["LocalLLM"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "LocalLLM":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialised = False
        return cls._instance

    def load(self) -> None:
        """Load model from disk. Called once at application startup."""
        if self._initialised:
            return
        logger.info("Loading model from %s …", MODEL_PATH)
        self._llm = Llama(
            model_path=MODEL_PATH,
            n_threads=N_THREADS,
            n_gpu_layers=N_GPU_LAYERS,
            n_ctx=N_CTX,
            verbose=False,
        )
        self._gen_lock = threading.Lock()
        self._initialised = True
        logger.info("Model loaded.")

    def generate(
        self,
        user_query: str,
        context_chunks: list[str] | None = None,
        max_tokens: int = MAX_TOKENS,
        temperature: float = TEMPERATURE,
    ) -> str:
        """
        Build a prompt from the system message, optional RAG context, and
        the user query, then run inference.

        Returns the generated text string.
        """
        if not self._initialised:
            raise RuntimeError("Model not loaded. Call LocalLLM().load() first.")

        context_block = ""
        if context_chunks:
            joined = "\n\n---\n\n".join(context_chunks)
            context_block = f"\n\n### Reference Material\n{joined}\n"

        prompt = (
            f"<|system|>\n{SYSTEM_PROMPT}{context_block}<|end|>\n"
            f"<|user|>\n{user_query}<|end|>\n"
            f"<|assistant|>\n"
        )

        with self._gen_lock:
            result = self._llm(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["<|end|>", "<|user|>"],
                echo=False,
            )

        return result["choices"][0]["text"].strip()


# Module-level singleton
llm = LocalLLM()
