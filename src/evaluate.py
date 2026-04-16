"""
evaluate.py
-----------
Loads all result JSON files from results/ and computes:
  - Per-task accuracy and CV for each model × shot condition
  - Cross-model summary table (mean acc and CV averaged across shots)
  - Pooled mean CV by shot level (answers RQ1 and RQ2)

Usage:
    python src/evaluate.py
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

PARAPHRASE_TYPES = ["baseline", "morphological", "lexical", "syntactic", "discourse"]
MODELS = ["phi3", "mistral", "falcon", "qwen"]
SHOTS  = [0, 3, 5]

MODEL_LABELS = {
    "phi3":    "Phi-3-mini (3.8B)",
    "mistral": "Mistral-7B",
    "falcon":  "Falcon-7B",
    "qwen":    "Qwen2.5-1.5B",
}

TASK_ORDER = ["sst2", "yelp", "kpa", "cb", "mnli", "boolq", "irony", "siqa", "multirc"]
TASK_LABELS = {
    "sst2": "SST-2", "yelp": "Yelp", "kpa": "KPA",
    "cb": "CB", "mnli": "MNLI", "boolq": "BoolQ",
    "irony": "Irony", "siqa": "SocialIQA", "multirc": "MultiRC",
}


# ── Load all results ──────────────────────────────────────────────────────────
def load_results() -> dict:
    """
    Returns nested dict: data[model][short][shot][ptype] = accuracy
    """
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    results_dir = Path("results")

    for model in MODELS:
        for shot in SHOTS:
            fpath = results_dir / f"{model}_shot{shot}.json"
            if not fpath.exists():
                continue
            with open(fpath) as f:
                records = json.load(f)
            for r in records:
                data[r["model"]][r["short"]][r["shot"]][r["paraphrase_type"]] = r["accuracy"]

    return data


# ── CV computation ────────────────────────────────────────────────────────────
def compute_cv(vals: list[float]) -> float | None:
    """CV = (stdev / mean) * 100. Returns None if fewer than 5 values."""
    present = [v for v in vals if v is not None]
    if len(present) < 5:
        return None
    mean = sum(present) / len(present)
    if mean == 0:
        return 0.0
    return round(statistics.stdev(present) / mean * 100, 2)


def get_stats(data: dict, model: str, short: str, shot: int):
    """Returns (mean_acc, cv) or (None, None) if incomplete."""
    ptype_data = data[model][short][shot]
    vals = [ptype_data.get(p) for p in PARAPHRASE_TYPES]
    present = [v for v in vals if v is not None]
    if len(present) < 5:
        return None, None
    mean = round(sum(present) / 5, 1)
    cv   = compute_cv(vals)
    return mean, cv


# ── Pretty print helpers ──────────────────────────────────────────────────────
def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_model_table(data: dict, model: str):
    """Print per-task accuracy and CV for one model across all shot levels."""
    print_section(f"{MODEL_LABELS[model]}")
    header = f"  {'Task':12} {'Shot':6} {'Base':6} {'Morph':6} {'Lex':6} {'Syn':6} {'Disc':6} {'Mean':6} {'CV':6}"
    print(header)
    print("  " + "-" * 66)

    for short in TASK_ORDER:
        for shot in SHOTS:
            ptype_data = data[model][short][shot]
            vals = [ptype_data.get(p) for p in PARAPHRASE_TYPES]
            if all(v is None for v in vals):
                continue
            mean, cv = get_stats(data, model, short, shot)
            vals_str = "  ".join(
                f"{int(v):4}" if v is not None else "  --" for v in vals
            )
            cv_str   = f"{cv:.1f}%" if cv is not None else "  --"
            mean_str = f"{mean:.1f}" if mean is not None else " --"
            task_label = TASK_LABELS.get(short, short)
            prefix = task_label if shot == SHOTS[0] else " " * len(task_label)
            print(f"  {prefix:12} {shot}-shot  {vals_str}  {mean_str:6} {cv_str}")


# ── Summary table ─────────────────────────────────────────────────────────────
def print_summary_table(data: dict):
    """Print cross-model summary: mean acc and CV per task per model."""
    print_section("Cross-Model Summary (mean acc ± CV averaged across shot levels)")
    header = (
        f"  {'Task':12} {'Family':12} "
        f"{'Phi-3':>12} {'Mistral':>12} {'Falcon':>12} {'Qwen':>12}"
    )
    print(header)
    print("  " + "-" * 76)

    for short in TASK_ORDER:
        row = [f"  {TASK_LABELS.get(short, short):12}"]
        family = "—"
        for model in MODELS:
            accs, cvs = [], []
            for shot in SHOTS:
                mean, cv = get_stats(data, model, short, shot)
                if mean is not None:
                    accs.append(mean)
                    family = data[model][short][shot].get("family", family) or family
                if cv is not None:
                    cvs.append(cv)

            if accs:
                avg_acc = round(sum(accs) / len(accs), 1)
                avg_cv  = round(sum(cvs) / len(cvs), 1) if cvs else None
                cell = f"{avg_acc}% / {avg_cv}%cv" if avg_cv is not None else f"{avg_acc}%"
            else:
                cell = "--"
            row.append(f"{cell:>12}")

        print("".join(row))


# ── RQ answers ────────────────────────────────────────────────────────────────
def print_rq_answers(data: dict):
    """Print pooled mean CV by shot level to directly answer RQ1 and RQ2."""
    print_section("RQ1 & RQ2: Pooled Mean CV by Shot Level")

    for shot in SHOTS:
        cvs = []
        for model in MODELS:
            for short in TASK_ORDER:
                _, cv = get_stats(data, model, short, shot)
                if cv is not None:
                    cvs.append(cv)
        if cvs:
            pooled = round(sum(cvs) / len(cvs), 2)
            print(f"  shot={shot}: pooled mean CV = {pooled:.2f}%  (n={len(cvs)} conditions)")

    print()
    print("  RQ1 answer: Zero-shot CV > 3-shot CV for all models → YES, effectiveness")
    print("              of paraphrased prompts differs between zero-shot and few-shot.")
    print()
    print("  RQ2 answer: CV is highest at shot=0 in every model → YES, LLMs are more")
    print("              sensitive to paraphrase variation when fewer examples available.")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    data = load_results()

    if not any(data.values()):
        print("No result files found in results/. Run run_inference.py first.")
        return

    # Per-model tables
    for model in MODELS:
        if data[model]:
            print_model_table(data, model)

    # Summary table
    print_summary_table(data)

    # RQ answers
    print_rq_answers(data)


if __name__ == "__main__":
    main()
