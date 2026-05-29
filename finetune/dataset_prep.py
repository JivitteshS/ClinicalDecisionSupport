"""
Dataset preparation for medical QA fine-tuning.

Supported datasets (auto-downloaded from HuggingFace Hub):
  - medmcqa         : MedMCQA — Indian medical entrance MCQ  (~187 k train)
  - medqa_usmle     : MedQA USMLE 4-option MCQ               (~10 k train)
  - pubmedqa         : PubMedQA — biomedical research QA     (~211 k train)

Output: JSONL files in data/processed/ with the format:
  {"prompt": "...", "completion": "..."}
"""
import argparse
import json
import logging
from pathlib import Path

from datasets import load_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


# ── Formatters ──────────────────────────────────────────────────────────────────

def format_medmcqa(row: dict) -> dict | None:
    """Convert MedMCQA row to instruction format."""
    options = {
        "a": row.get("opa", ""),
        "b": row.get("opb", ""),
        "c": row.get("opc", ""),
        "d": row.get("opd", ""),
    }
    cop = str(row.get("cop", "")).lower()          # correct option key (0-3 → a-d)
    key_map = {"0": "a", "1": "b", "2": "c", "3": "d"}
    correct_key = key_map.get(cop, cop)
    correct_ans = options.get(correct_key, "")

    if not correct_ans:
        return None

    option_str = "\n".join(f"  {k.upper()}. {v}" for k, v in options.items() if v)
    explanation = row.get("exp", "").strip()

    prompt = (
        f"Question: {row['question']}\n\n"
        f"Options:\n{option_str}\n\n"
        f"Choose the correct answer and explain your reasoning."
    )
    completion = (
        f"The correct answer is {correct_key.upper()}. {correct_ans}."
        + (f"\n\nExplanation: {explanation}" if explanation else "")
    )
    return {"prompt": prompt, "completion": completion}


def format_medqa(row: dict) -> dict | None:
    """Convert MedQA USMLE row to instruction format."""
    options = row.get("options", {})
    answer_idx = row.get("answer_idx", "")
    answer_text = options.get(answer_idx, "")

    if not answer_text:
        return None

    option_str = "\n".join(f"  {k}. {v}" for k, v in options.items())
    prompt = (
        f"Question: {row['question']}\n\n"
        f"Options:\n{option_str}\n\n"
        f"Choose the correct answer and explain your reasoning."
    )
    completion = f"The correct answer is {answer_idx}. {answer_text}."
    return {"prompt": prompt, "completion": completion}


def format_pubmedqa(row: dict) -> dict | None:
    """Convert PubMedQA row to instruction format."""
    context_list = row.get("context", {}).get("contexts", [])
    context = " ".join(context_list[:3]) if context_list else ""
    answer   = row.get("final_decision", "")
    long_ans = row.get("long_answer", "")

    if not answer:
        return None

    prompt = (
        (f"Context: {context}\n\n" if context else "")
        + f"Question: {row['question']}\n\nAnswer yes, no, or maybe and explain."
    )
    completion = f"{answer.capitalize()}. {long_ans}".strip()
    return {"prompt": prompt, "completion": completion}


DATASET_CONFIGS = {
    "medmcqa": {
        "hf_id":    "medmcqa",
        "split":    "train",
        "formatter": format_medmcqa,
    },
    "medqa_usmle": {
        "hf_id":    "bigbio/med_qa",
        "name":     "med_qa_en_source",
        "split":    "train",
        "formatter": format_medqa,
    },
    "pubmedqa": {
        "hf_id":    "qiaojin/PubMedQA",
        "name":     "pqa_labeled",
        "split":    "train",
        "formatter": format_pubmedqa,
    },
}


# ── Main ────────────────────────────────────────────────────────────────────────

def prepare(dataset_name: str, max_samples: int | None = None) -> Path:
    cfg = DATASET_CONFIGS[dataset_name]
    logger.info("Loading dataset: %s", cfg["hf_id"])

    load_kwargs = {"path": cfg["hf_id"], "split": cfg["split"]}
    if "name" in cfg:
        load_kwargs["name"] = cfg["name"]

    ds = load_dataset(**load_kwargs)
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    formatter = cfg["formatter"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{dataset_name}.jsonl"

    written = 0
    skipped = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for row in ds:
            formatted = formatter(row)
            if formatted is None:
                skipped += 1
                continue
            fh.write(json.dumps(formatted, ensure_ascii=False) + "\n")
            written += 1

    logger.info("Wrote %d rows to %s (%d skipped)", written, out_path, skipped)
    return out_path


def merge_all(output_name: str = "combined_medical_qa.jsonl") -> Path:
    """Merge all processed JSONL files into one shuffled dataset."""
    import random

    all_rows: list[dict] = []
    for p in OUTPUT_DIR.glob("*.jsonl"):
        if p.stem == output_name.replace(".jsonl", ""):
            continue
        with p.open() as fh:
            all_rows.extend(json.loads(line) for line in fh)

    random.shuffle(all_rows)
    out_path = OUTPUT_DIR / output_name
    with out_path.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info("Merged %d rows → %s", len(all_rows), out_path)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASET_CONFIGS), default="medmcqa")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--merge", action="store_true", help="Merge all processed datasets")
    args = parser.parse_args()

    if args.merge:
        merge_all()
    else:
        prepare(args.dataset, args.max_samples)
