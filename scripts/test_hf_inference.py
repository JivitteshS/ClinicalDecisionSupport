"""
test_hf_inference.py
====================
Finds a working HF router provider for Llama-3.2-3B-Instruct and
runs a real clinical test question. No InferenceClient used.

Run:
    python scripts/test_hf_inference.py
"""

import os, sys, json, requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

if not HF_TOKEN:
    sys.exit("ERROR: HF_TOKEN not set in .env")

print(f"Token : {HF_TOKEN[:8]}...{HF_TOKEN[-4:]}")
print(f"Model : {HF_MODEL}\n")

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

def build_llama3_prompt(system: str, user: str) -> str:
    """Manually format Llama 3.2 prompt — bypasses server-side chat_template."""
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )

# featherless-ai: /chat/completions fails (chat_template bug), try /completions instead
STRATEGIES = [
    {
        "label":   "featherless-ai  /v1/completions  (raw prompt)",
        "url":     f"https://router.huggingface.co/featherless-ai/v1/completions",
        "payload": {
            "model":       HF_MODEL,
            "prompt":      build_llama3_prompt(
                               "You are a clinical decision-support assistant.",
                               "A 2-year-old has fast breathing and chest indrawing. What is the classification in one sentence?",
                           ),
            "max_tokens":  80,
            "temperature": 0.0,
            "stop":        ["<|eot_id|>", "<|end_of_text|>"],
        },
        "get_text": lambda d: d["choices"][0]["text"].strip(),
    },
    {
        "label":   "featherless-ai  /v1/chat/completions  (messages)",
        "url":     f"https://router.huggingface.co/featherless-ai/v1/chat/completions",
        "payload": {
            "model":       HF_MODEL,
            "messages":    [
                {"role": "system", "content": "You are a clinical decision-support assistant."},
                {"role": "user",   "content": "A 2-year-old has fast breathing and chest indrawing. What is the classification in one sentence?"},
            ],
            "max_tokens":  80,
            "temperature": 0.0,
        },
        "get_text": lambda d: d["choices"][0]["message"]["content"].strip(),
    },
]

def try_strategy(s: dict) -> str | None:
    print(f"  Trying {s['label']} ... ", end="", flush=True)
    try:
        resp = requests.post(s["url"], headers=HEADERS, json=s["payload"], timeout=180)
        if resp.status_code == 200:
            answer = s["get_text"](resp.json())
            print(f"OK ({resp.elapsed.total_seconds():.1f}s)")
            return answer
        err = resp.json().get("error", resp.text)
        if isinstance(err, dict):
            err = err.get("message", str(err))
        print(f"FAIL {resp.status_code}: {str(err)[:90]}")
        return None
    except requests.exceptions.Timeout:
        print("FAIL timed out (180s)")
        return None
    except Exception as e:
        print(f"FAIL {e}")
        return None

# ── Try each strategy ─────────────────────────────────────────────────────────
working_strategy = None
working_answer   = None

print("Trying strategies:\n")
for s in STRATEGIES:
    answer = try_strategy(s)
    if answer:
        working_strategy = s
        working_answer   = answer
        break

print()

if not working_strategy:
    print("FAIL: Nothing worked. Options:")
    print("  1. Accept the Llama 3.2 licence: https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct")
    print("  2. Check HF_TOKEN read access")
    print("  3. Use Groq (free, very fast): https://console.groq.com -> get GROQ_API_KEY")
    sys.exit(1)

# ── Success ───────────────────────────────────────────────────────────────────
print(f"\nWorking: {working_strategy['label']}")
print(f"URL    : {working_strategy['url']}")
print(f"\nResponse:\n{'-'*60}")
print(working_answer)
print(f"{'-'*60}")
print("\nOK - inference is working.")
