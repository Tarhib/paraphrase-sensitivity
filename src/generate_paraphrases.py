"""
generate_paraphrases.py
-----------------------
Builds five linguistically distinct instruction variants (paraphrase types)
for each SNI task. Variants follow the taxonomy of Wahle et al. (2024):
  baseline, morphological, lexical, syntactic, discourse

Output: data/paraphrases.json  — dict keyed by task short name

Usage:
    python src/generate_paraphrases.py
"""

import json
import re
from pathlib import Path

# ── Paraphrase type definitions ───────────────────────────────────────────────
PARAPHRASE_TYPES = ["baseline", "morphological", "lexical", "syntactic", "discourse"]


def morphological(text: str) -> str:
    """Modal verb and verb-form substitutions."""
    rules = [
        (r"\bshould\b", "must"),
        (r"\bclassify\b", "label"),
        (r"\bdetermine\b", "identify"),
        (r"\bpredict\b", "infer"),
        (r"\bidentify\b", "detect"),
        (r"\bchoose\b", "select"),
        (r"\bprovide\b", "give"),
        (r"\bindicate\b", "specify"),
    ]
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def lexical(text: str) -> str:
    """Content word synonym replacement."""
    rules = [
        (r"\bsentiment\b", "opinion polarity"),
        (r"\bclassification\b", "categorization"),
        (r"\btext\b", "passage"),
        (r"\bclassify\b", "categorize"),
        (r"\bdetermine\b", "assess"),
        (r"\bpositive\b", "favorable"),
        (r"\bnegative\b", "unfavorable"),
        (r"\binput\b", "given text"),
        (r"\boutput\b", "response"),
        (r"\blabel\b", "tag"),
        (r"\btask\b", "assignment"),
    ]
    for pattern, replacement in rules:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


def syntactic(text: str) -> str:
    """Restructure as a conditional embedded instruction."""
    text = text.strip().rstrip(".")
    return f"For the input provided below, your task is as follows: {text}."


def discourse(text: str) -> str:
    """Add explicit contextual framing and output-format guidance."""
    text = text.strip().rstrip(".")
    return (
        f"Read the following input carefully. "
        f"Then, {text.lower()}. "
        f"Output only the label without any explanation or additional text."
    )


TRANSFORM_FNS = {
    "baseline":     lambda t: t,
    "morphological": morphological,
    "lexical":      lexical,
    "syntactic":    syntactic,
    "discourse":    discourse,
}


def build_paraphrases(task_data: dict) -> dict[str, str]:
    """Return dict mapping paraphrase_type → instruction string."""
    definition = task_data.get("definition", "").strip()
    if not definition:
        definition = "Classify the input into one of the valid labels."

    return {
        ptype: TRANSFORM_FNS[ptype](definition)
        for ptype in PARAPHRASE_TYPES
    }


def main():
    task_dir = Path("data/tasks")
    if not task_dir.exists():
        raise FileNotFoundError(
            "data/tasks/ not found. Run download_data.py first."
        )

    paraphrases = {}
    print("Generating paraphrases...\n")

    for task_file in sorted(task_dir.glob("*.json")):
        with open(task_file) as f:
            td = json.load(f)

        short   = td["short"]
        variants = build_paraphrases(td)
        paraphrases[short] = {
            "task":       td["task"],
            "family":     td["family"],
            "label_space": td["label_space"],
            "variants":   variants,
        }

        print(f"  {short:12}  baseline: {variants['baseline'][:60]}...")
        for ptype in PARAPHRASE_TYPES[1:]:
            print(f"  {' ':12}  {ptype}: {variants[ptype][:60]}...")
        print()

    out_path = Path("data/paraphrases.json")
    with open(out_path, "w") as f:
        json.dump(paraphrases, f, indent=2)

    print(f"Saved {len(paraphrases)} tasks → {out_path}")


if __name__ == "__main__":
    main()
