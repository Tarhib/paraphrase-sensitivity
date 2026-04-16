"""
run_inference.py
----------------
Runs LLM inference for one or all models across one or all shot levels.
Loads each model once, evaluates all tasks and paraphrase types, then
releases GPU memory before loading the next model.

Usage:
    python src/run_inference.py --model phi3 --shot 0
    python src/run_inference.py --model mistral --shot 3
    python src/run_inference.py --model all --shot all

Supported models: phi3, mistral, falcon, qwen
Supported shots:  0, 3, 5, all

Results are saved to results/<model>_shot<k>.json
"""

import argparse
import json
import re
import gc
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

# ── Model registry ────────────────────────────────────────────────────────────
MODEL_IDS = {
    "phi3":    "microsoft/Phi-3-mini-4k-instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.1",
    "falcon":  "tiiuae/falcon-7b-instruct",
    "qwen":    "Qwen/Qwen2.5-1.5B-Instruct",
}

SHOT_LEVELS = [0, 3, 5]
PARAPHRASE_TYPES = ["baseline", "morphological", "lexical", "syntactic", "discourse"]
MAX_NEW_TOKENS = 32


# ── Label normalisation ───────────────────────────────────────────────────────
LABEL_ALIASES = {
    "true": "yes", "false": "no",
    "entails": "entailment", "entail": "entailment",
    "contradicts": "contradiction", "contradict": "contradiction",
    "neutral": "neutral",
    "positive": "positive", "favorable": "positive", "good": "positive",
    "negative": "negative", "unfavorable": "negative", "bad": "negative",
    "irony": "irony", "ironic": "irony",
    "non_irony": "non_irony", "not irony": "non_irony",
    "answerable": "Answerable", "unanswerable": "Unanswerable",
}


def normalise(raw: str, label_space: list[str]) -> str:
    """Extract the predicted label from raw model output."""
    # Strip common preambles
    for prefix in ["answer:", "output:", "the answer is", "label:"]:
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix):].strip()

    # Exact match (case-insensitive)
    for label in label_space:
        if raw.lower() == label.lower():
            return label

    # Alias lookup
    first_token = raw.split()[0].lower().rstrip(".,;:") if raw.split() else ""
    if first_token in LABEL_ALIASES:
        candidate = LABEL_ALIASES[first_token]
        for label in label_space:
            if candidate.lower() == label.lower():
                return label

    # Substring match
    for label in label_space:
        if label.lower() in raw.lower():
            return label

    # Fallback — return first token
    return raw.split()[0] if raw.split() else ""


# ── Prompt builder ────────────────────────────────────────────────────────────
def build_prompt(
    instruction: str,
    label_space: list[str],
    test_input: str,
    few_shot_examples: list[dict],
    shot: int,
) -> str:
    """Construct a prompt following the Wahle et al. (2024) template."""
    label_hint = " | ".join(label_space)
    lines = [
        f"{instruction}",
        f"Labels: {label_hint}",
        "",
    ]

    # Add few-shot examples
    for ex in few_shot_examples[:shot]:
        lines.append(f"Input: {ex['input']}")
        lines.append(f"Output: {ex['output'][0]}")
        lines.append("")

    lines.append(f"Input: {test_input}")
    lines.append("Output:")

    return "\n".join(lines)


# ── Inference ─────────────────────────────────────────────────────────────────
def load_model(model_name: str):
    """Load tokenizer and model in 16-bit precision."""
    model_id = MODEL_IDS[model_name]
    print(f"\nLoading {model_name} ({model_id})...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"  Loaded. Device: {next(model.parameters()).device}")
    return tokenizer, model


def run_single(
    tokenizer,
    model,
    prompt: str,
    model_name: str,
) -> str:
    """Run one inference call, return decoded output string."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only newly generated tokens
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ── Main evaluation loop ──────────────────────────────────────────────────────
def evaluate_model(model_name: str, shot: int, tokenizer, model) -> list[dict]:
    """Evaluate one model at one shot level across all tasks and paraphrase types."""
    paraphrase_path = Path("data/paraphrases.json")
    if not paraphrase_path.exists():
        raise FileNotFoundError("Run generate_paraphrases.py first.")

    with open(paraphrase_path) as f:
        paraphrases = json.load(f)

    task_dir = Path("data/tasks")
    records = []

    for short, para_data in paraphrases.items():
        task_file = task_dir / f"{para_data['task']}.json"
        if not task_file.exists():
            print(f"  [skip] {short} — task file missing")
            continue

        with open(task_file) as f:
            task_data = json.load(f)

        label_space     = para_data["label_space"]
        test_examples   = task_data["test"]
        train_examples  = task_data["train"]

        for ptype in PARAPHRASE_TYPES:
            instruction = para_data["variants"][ptype]
            correct = 0

            pbar_desc = f"{model_name} | shot={shot} | {short} | {ptype}"
            for ex in tqdm(test_examples, desc=pbar_desc, leave=False):
                prompt = build_prompt(
                    instruction=instruction,
                    label_space=label_space,
                    test_input=ex["input"],
                    few_shot_examples=train_examples,
                    shot=shot,
                )
                raw_output = run_single(tokenizer, model, prompt, model_name)
                predicted  = normalise(raw_output, label_space)
                gold       = ex["output"][0]
                if predicted.lower() == gold.lower():
                    correct += 1

            accuracy = round(correct / len(test_examples) * 100, 1)
            record = {
                "task":            para_data["task"],
                "short":           short,
                "family":          para_data["family"],
                "model":           model_name,
                "shot":            shot,
                "paraphrase_type": ptype,
                "accuracy":        accuracy,
                "n_test":          len(test_examples),
            }
            records.append(record)
            print(f"  {short:10} | {ptype:14} | shot={shot} | acc={accuracy}%")

    return records


def free_model(model, tokenizer):
    """Release GPU memory."""
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("GPU memory released.")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Run LLM paraphrase sensitivity inference")
    parser.add_argument(
        "--model",
        type=str,
        default="phi3",
        choices=list(MODEL_IDS.keys()) + ["all"],
        help="Model to evaluate (or 'all' for all models)",
    )
    parser.add_argument(
        "--shot",
        type=str,
        default="0",
        choices=["0", "3", "5", "all"],
        help="Shot level (or 'all' for 0, 3, 5)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    models_to_run = list(MODEL_IDS.keys()) if args.model == "all" else [args.model]
    shots_to_run  = SHOT_LEVELS if args.shot == "all" else [int(args.shot)]

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    for model_name in models_to_run:
        tokenizer, model = load_model(model_name)

        for shot in shots_to_run:
            out_path = results_dir / f"{model_name}_shot{shot}.json"
            if out_path.exists():
                print(f"\n[skip] {out_path} already exists — delete to re-run")
                continue

            print(f"\n{'='*60}")
            print(f"Model: {model_name}  |  Shot: {shot}")
            print(f"{'='*60}")
            t0 = time.time()

            records = evaluate_model(model_name, shot, tokenizer, model)

            with open(out_path, "w") as f:
                json.dump(records, f, indent=2)

            elapsed = round((time.time() - t0) / 60, 1)
            print(f"\nSaved {len(records)} records → {out_path}  ({elapsed} min)")

        free_model(model, tokenizer)

    print("\nAll inference complete.")


if __name__ == "__main__":
    main()
