"""
Fine-tune Llama 3.2 3B on medical QA data using Unsloth + LoRA.

Requirements:
  pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
  pip install datasets trl transformers accelerate bitsandbytes

Usage:
  python finetune/train.py --data data/processed/combined_medical_qa.jsonl

The script will save a GGUF Q4_K_M quantised model to models/ at the end.
"""
import argparse
import json
import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR   = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ── Hyperparameters (edit or override via CLI) ──────────────────────────────────

DEFAULTS = {
    "model_id":        "unsloth/Llama-3.2-3B-Instruct",
    "max_seq_length":  2048,
    "load_in_4bit":    True,       # QLoRA — reduces VRAM from ~6 GB to ~4 GB
    "lora_r":          16,
    "lora_alpha":      32,
    "lora_dropout":    0.05,
    "target_modules":  ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    "epochs":          3,
    "batch_size":      4,
    "grad_accum":      4,           # effective batch = 16
    "lr":              2e-4,
    "warmup_ratio":    0.03,
    "weight_decay":    0.01,
    "max_steps":       -1,          # -1 = full dataset
    "save_steps":      200,
    "output_dir":      str(MODELS_DIR / "lora_adapter"),
}


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def format_for_sft(row: dict) -> str:
    """
    Build a Llama 3 chat-style string the SFT trainer can learn from.
    """
    return (
        "<|system|>\nYou are a clinical decision support assistant.<|end|>\n"
        f"<|user|>\n{row['prompt']}<|end|>\n"
        f"<|assistant|>\n{row['completion']}<|end|>\n"
    )


def main(args) -> None:
    # ── Imports are local so the module can be imported without GPU ─────────────
    from unsloth import FastLanguageModel
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments

    # ── Load base model with Unsloth ────────────────────────────────────────────
    logger.info("Loading base model: %s", args.model_id)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name      = args.model_id,
        max_seq_length  = args.max_seq_length,
        dtype           = None,          # auto-detect
        load_in_4bit    = args.load_in_4bit,
    )

    # ── Attach LoRA adapters ────────────────────────────────────────────────────
    logger.info("Attaching LoRA adapters (r=%d, alpha=%d)", args.lora_r, args.lora_alpha)
    model = FastLanguageModel.get_peft_model(
        model,
        r                  = args.lora_r,
        lora_alpha         = args.lora_alpha,
        lora_dropout       = args.lora_dropout,
        target_modules     = DEFAULTS["target_modules"],
        bias               = "none",
        use_gradient_checkpointing = "unsloth",
        random_state       = 42,
    )

    # ── Dataset ─────────────────────────────────────────────────────────────────
    logger.info("Loading dataset: %s", args.data)
    rows  = load_jsonl(args.data)
    texts = [format_for_sft(r) for r in rows]
    ds    = Dataset.from_dict({"text": texts})

    split = ds.train_test_split(test_size=0.02, seed=42)
    train_ds = split["train"]
    eval_ds  = split["test"]
    logger.info("Train: %d rows | Eval: %d rows", len(train_ds), len(eval_ds))

    # ── Training arguments ──────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir                  = args.output_dir,
        num_train_epochs            = args.epochs,
        per_device_train_batch_size = args.batch_size,
        gradient_accumulation_steps = args.grad_accum,
        learning_rate               = args.lr,
        warmup_ratio                = args.warmup_ratio,
        weight_decay                = args.weight_decay,
        lr_scheduler_type           = "cosine",
        fp16                        = not args.bf16,
        bf16                        = args.bf16,
        logging_steps               = 25,
        save_steps                  = args.save_steps,
        evaluation_strategy         = "steps",
        eval_steps                  = args.save_steps,
        load_best_model_at_end      = True,
        report_to                   = "none",
        seed                        = 42,
        max_steps                   = args.max_steps if args.max_steps > 0 else -1,
    )

    trainer = SFTTrainer(
        model           = model,
        tokenizer       = tokenizer,
        train_dataset   = train_ds,
        eval_dataset    = eval_ds,
        dataset_text_field = "text",
        max_seq_length  = args.max_seq_length,
        args            = training_args,
    )

    # ── Train ───────────────────────────────────────────────────────────────────
    logger.info("Starting training …")
    trainer.train()

    # ── Save LoRA adapter ────────────────────────────────────────────────────────
    adapter_path = Path(args.output_dir)
    model.save_pretrained(str(adapter_path))
    tokenizer.save_pretrained(str(adapter_path))
    logger.info("LoRA adapter saved to %s", adapter_path)

    # ── Export merged GGUF for llama.cpp ─────────────────────────────────────────
    gguf_path = str(MODELS_DIR / "llama-3.2-3b-medical-q4_k_m.gguf")
    logger.info("Exporting GGUF Q4_K_M → %s", gguf_path)
    model.save_pretrained_gguf(
        str(MODELS_DIR / "llama-3.2-3b-medical"),
        tokenizer,
        quantization_method = "q4_k_m",
    )
    logger.info("Export complete. Fine-tuning done!")


# ── CLI ──────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Llama 3.2 3B on medical QA")
    parser.add_argument("--data",          default="data/processed/combined_medical_qa.jsonl")
    parser.add_argument("--model_id",      default=DEFAULTS["model_id"])
    parser.add_argument("--max_seq_length",type=int,   default=DEFAULTS["max_seq_length"])
    parser.add_argument("--load_in_4bit",  action="store_true", default=True)
    parser.add_argument("--lora_r",        type=int,   default=DEFAULTS["lora_r"])
    parser.add_argument("--lora_alpha",    type=int,   default=DEFAULTS["lora_alpha"])
    parser.add_argument("--lora_dropout",  type=float, default=DEFAULTS["lora_dropout"])
    parser.add_argument("--epochs",        type=int,   default=DEFAULTS["epochs"])
    parser.add_argument("--batch_size",    type=int,   default=DEFAULTS["batch_size"])
    parser.add_argument("--grad_accum",    type=int,   default=DEFAULTS["grad_accum"])
    parser.add_argument("--lr",            type=float, default=DEFAULTS["lr"])
    parser.add_argument("--warmup_ratio",  type=float, default=DEFAULTS["warmup_ratio"])
    parser.add_argument("--weight_decay",  type=float, default=DEFAULTS["weight_decay"])
    parser.add_argument("--max_steps",     type=int,   default=DEFAULTS["max_steps"])
    parser.add_argument("--save_steps",    type=int,   default=DEFAULTS["save_steps"])
    parser.add_argument("--output_dir",    default=DEFAULTS["output_dir"])
    parser.add_argument("--bf16",          action="store_true",
                        help="Use bfloat16 instead of float16 (A100 / H100 recommended)")
    args = parser.parse_args()
    main(args)
