"""
download_data.py
----------------
Downloads the 9 SuperNatural Instructions (SNI) task files used in this study
directly from the AllenAI GitHub repository and saves them to data/tasks/.

Usage:
    python src/download_data.py
"""

import os
import json
import requests
from pathlib import Path

# ── Task registry ────────────────────────────────────────────────────────────
TASKS = {
    "sst2":    "task363_sst2_polarity_classification",
    "yelp":    "task475_yelp_polarity_classification",
    "kpa":     "task1285_kpa_keypoint_matching",
    "cb":      "task1388_cb_entailment",
    "mnli":    "task199_mnli_classification",
    "boolq":   "task380_boolq_yes_no_question",
    "irony":   "task386_semeval_2018_task3_irony_detection",
    "siqa":    "task384_socialiqa_question_classification",
    "multirc": "task050_multirc_answerability",
}

TASK_FAMILIES = {
    "sst2": "sentiment", "yelp": "sentiment",
    "kpa": "topic",
    "cb": "nli", "mnli": "nli",
    "boolq": "reading",
    "irony": "pragmatics",
    "siqa": "commonsense",
    "multirc": "qa",
}

BASE_URL = (
    "https://raw.githubusercontent.com/allenai/natural-instructions"
    "/master/tasks/{task_name}.json"
)

N_TEST  = 100
N_TRAIN = 20


def download_task(short: str, task_name: str, out_dir: Path) -> dict:
    """Download one SNI task file, sample test + train rows, save locally."""
    out_path = out_dir / f"{task_name}.json"

    if out_path.exists():
        print(f"  [skip] {short} — already downloaded")
        with open(out_path) as f:
            return json.load(f)

    url = BASE_URL.format(task_name=task_name)
    print(f"  [fetch] {short} — {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    raw = resp.json()

    # Sample instances
    instances = raw.get("Instances", [])
    if len(instances) < N_TEST + N_TRAIN:
        raise ValueError(
            f"Task {short} has only {len(instances)} instances "
            f"(need {N_TEST + N_TRAIN})"
        )

    # Fixed seed for reproducibility
    import random
    random.seed(42)
    shuffled = instances.copy()
    random.shuffle(shuffled)

    task_data = {
        "task":        task_name,
        "short":       short,
        "family":      TASK_FAMILIES[short],
        "definition":  raw.get("Definition", [""])[0],
        "label_space": sorted({inst["output"][0] for inst in instances}),
        "test":        shuffled[:N_TEST],
        "train":       shuffled[N_TEST: N_TEST + N_TRAIN],
    }

    with open(out_path, "w") as f:
        json.dump(task_data, f, indent=2)

    print(f"         saved → {out_path}  "
          f"({len(task_data['test'])} test, {len(task_data['train'])} train)")
    return task_data


def main():
    out_dir = Path("data/tasks")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading SNI tasks...\n")
    summary = []
    for short, task_name in TASKS.items():
        try:
            td = download_task(short, task_name, out_dir)
            summary.append({
                "short":      short,
                "task":       task_name,
                "family":     TASK_FAMILIES[short],
                "labels":     td["label_space"],
                "n_test":     len(td["test"]),
                "n_train":    len(td["train"]),
            })
        except Exception as e:
            print(f"  [ERROR] {short}: {e}")

    # Save index
    index_path = Path("data/task_index.json")
    with open(index_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone. {len(summary)}/{len(TASKS)} tasks downloaded.")
    print(f"Index saved to {index_path}")

    print("\nTask summary:")
    print(f"  {'Short':10} {'Family':12} {'Labels'}")
    for s in summary:
        print(f"  {s['short']:10} {s['family']:12} {s['labels']}")


if __name__ == "__main__":
    main()
