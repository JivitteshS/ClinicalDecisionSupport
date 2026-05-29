"""
Evaluation script — compare base model vs fine-tuned model on held-out
medical QA data.

Metrics:
  - Exact match accuracy    (for MCQ)
  - ROUGE-L F1              (for open-ended)
  - Average answer length

Usage:
  python eval/evaluate.py \
      --base_model  models/llama-3.2-3b-q4_k_m.gguf \
      --ft_model    models/llama-3.2-3b-medical-q4_k_m.gguf \
      --data        data/processed/medmcqa.jsonl \
      --n_samples   200
"""
import argparse
import json
import logging
import re
from pathlib import Path

from rouge_score import rouge_scorer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a clinical decision support assistant. "
    "Answer the following medical question concisely and accurately."
)


def load_model(gguf_path: str):
    from llama_cpp import Llama
    return Llama(model_path=gguf_path, n_ctx=2048, n_threads=4, verbose=False)


def build_prompt(question: str) -> str:
    return (
        f"<|system|>\n{SYSTEM_PROMPT}<|end|>\n"
        f"<|user|>\n{question}<|end|>\n"
        f"<|assistant|>\n"
    )


def generate(model, prompt: str, max_tokens: int = 256) -> str:
    result = model(prompt, max_tokens=max_tokens, temperature=0.0,
                   stop=["<|end|>", "<|user|>"], echo=False)
    return result["choices"][0]["text"].strip()


def extract_option_letter(text: str) -> str | None:
    """Try to extract a single capital letter answer from the model output."""
    match = re.search(r"\b([A-Da-d])\b", text[:50])
    return match.group(1).upper() if match else None


def evaluate_model(model, samples: list[dict], scorer) -> dict:
    exact_matches = 0
    rouge_scores  = []
    lengths       = []
    mcq_total     = 0

    for sample in tqdm(samples, desc="Evaluating"):
        prompt   = build_prompt(sample["prompt"])
        answer   = generate(model, prompt)
        lengths.append(len(answer.split()))

        # ROUGE-L
        if sample.get("completion"):
            score = scorer.score(sample["completion"], answer)
            rouge_scores.append(score["rougeL"].fmeasure)

        # Exact match (MCQ) — look for letter match
        pred_letter = extract_option_letter(answer)
        ref_letter  = extract_option_letter(sample.get("completion", ""))
        if pred_letter and ref_letter:
            mcq_total += 1
            if pred_letter == ref_letter:
                exact_matches += 1

    return {
        "exact_match_accuracy": exact_matches / mcq_total if mcq_total else None,
        "mcq_total":            mcq_total,
        "rouge_l_mean":         sum(rouge_scores) / len(rouge_scores) if rouge_scores else None,
        "avg_answer_length":    sum(lengths) / len(lengths),
        "n_samples":            len(samples),
    }


def main(args):
    logger.info("Loading evaluation data …")
    with open(args.data, encoding="utf-8") as fh:
        samples = [json.loads(line) for line in fh]

    if args.n_samples and args.n_samples < len(samples):
        import random
        random.seed(42)
        samples = random.sample(samples, args.n_samples)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    results: dict[str, dict] = {}

    if args.base_model:
        logger.info("Evaluating BASE model: %s", args.base_model)
        base = load_model(args.base_model)
        results["base"] = evaluate_model(base, samples, scorer)
        del base

    if args.ft_model:
        logger.info("Evaluating FINE-TUNED model: %s", args.ft_model)
        ft = load_model(args.ft_model)
        results["fine_tuned"] = evaluate_model(ft, samples, scorer)
        del ft

    # ── Print results ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for model_name, metrics in results.items():
        print(f"\n[{model_name.upper()}]")
        for k, v in metrics.items():
            if v is None:
                print(f"  {k:<30} N/A")
            elif isinstance(v, float):
                print(f"  {k:<30} {v:.4f}")
            else:
                print(f"  {k:<30} {v}")

    # ── Save JSON ──────────────────────────────────────────────────────────────
    out_path = Path("eval/results.json")
    out_path.parent.mkdir(exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(results, fh, indent=2)
    logger.info("Results saved to %s", out_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned model")
    parser.add_argument("--base_model",  default=None, help="Path to base GGUF model")
    parser.add_argument("--ft_model",    default=None, help="Path to fine-tuned GGUF model")
    parser.add_argument("--data",        required=True, help="JSONL eval data path")
    parser.add_argument("--n_samples",   type=int, default=200)
    args = parser.parse_args()
    main(args)
