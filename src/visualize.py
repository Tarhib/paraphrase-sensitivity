"""
visualize.py
------------
Generates all figures used in the paper from the results/ JSON files.

Figures produced:
  figA_cv_phi3.png       — CV per task per shot (Phi-3-mini, blue palette)
  figB_cv_mistral.png    — CV per task per shot (Mistral-7B, green palette)
  figC_cv_falcon.png     — CV per task per shot (Falcon-7B, orange palette)
  figD_cv_qwen.png       — CV per task per shot (Qwen2.5-1.5B, purple palette)
  fig1_cv_by_shot.png    — Pooled mean CV by shot level, all models
  fig2_accuracy_heatmap.png — Accuracy heatmap model × paraphrase type
  fig3_siqa_sensitivity.png — Qwen SocialIQA sensitivity across shots
  fig5_ptype_wins.png    — Paraphrase type win counts per model
  fig6_accuracy_trend.png — Accuracy trend across shot levels

Usage:
    python src/visualize.py
"""

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi":    150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":     True,
    "grid.alpha":    0.3,
    "grid.linestyle": "--",
})

PARAPHRASE_TYPES = ["baseline", "morphological", "lexical", "syntactic", "discourse"]
MODELS  = ["phi3", "mistral", "falcon", "qwen"]
SHOTS   = [0, 3, 5]
CLIP    = 15.0

MODEL_LABELS = {
    "phi3":    "Phi-3-mini (3.8B)",
    "mistral": "Mistral-7B",
    "falcon":  "Falcon-7B",
    "qwen":    "Qwen2.5-1.5B",
}

# Each model gets its own color trio for 0/3/5-shot
MODEL_SHOT_COLORS = {
    "phi3":    {0: "#E53935", 3: "#43A047", 5: "#1E88E5"},  # red/green/blue
    "mistral": {0: "#D81B60", 3: "#00897B", 5: "#3949AB"},  # pink/teal/indigo
    "falcon":  {0: "#F4511E", 3: "#7CB342", 5: "#039BE5"},  # deep-orange/lime/cyan
    "qwen":    {0: "#8E24AA", 3: "#FB8C00", 5: "#00ACC1"},  # purple/amber/cyan
}

MODEL_COLORS = {
    "phi3":    "#2196F3",
    "mistral": "#4CAF50",
    "falcon":  "#FF9800",
    "qwen":    "#9C27B0",
}

TASK_ORDER = ["sst2", "yelp", "kpa", "cb", "mnli", "boolq", "irony", "siqa", "multirc"]
TASK_LABELS_SHORT = {
    "sst2": "SST-2", "yelp": "Yelp", "kpa": "KPA",
    "cb": "CB", "mnli": "MNLI", "boolq": "BoolQ",
    "irony": "Irony", "siqa": "SocialIQA", "multirc": "MultiRC",
}
PTYPES_DISPLAY = ["Baseline", "Morphological", "Lexical", "Syntactic", "Discourse"]
PTYPE_COLORS   = ["#607D8B", "#2196F3", "#4CAF50", "#F44336", "#FF9800"]


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data() -> dict:
    """Returns data[model][short][shot][ptype] = accuracy."""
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


def get_cv(data, model, short, shot) -> float | None:
    vals = [data[model][short][shot].get(p) for p in PARAPHRASE_TYPES]
    present = [v for v in vals if v is not None]
    if len(present) < 5:
        return None
    mean = sum(present) / 5
    if mean == 0:
        return 0.0
    return round(statistics.stdev(present) / mean * 100, 2)


def get_mean(data, model, short, shot) -> float | None:
    vals = [data[model][short][shot].get(p) for p in PARAPHRASE_TYPES]
    present = [v for v in vals if v is not None]
    if len(present) < 5:
        return None
    return round(sum(present) / 5, 1)


# ── Figure helpers ────────────────────────────────────────────────────────────
def save(fig, name: str, out_dir: Path):
    path_png = out_dir / f"{name}.png"
    path_pdf = out_dir / f"{name}.pdf"
    fig.savefig(path_png, bbox_inches="tight", dpi=150)
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path_png.name}")


# ── Per-model CV figures (figA–figD) ─────────────────────────────────────────
def fig_cv_per_model(data: dict, model: str, tasks: list[str], out_dir: Path, name: str):
    colors = MODEL_SHOT_COLORS[model]
    n      = len(tasks)
    x      = np.arange(n)
    width  = 0.26

    fig, ax = plt.subplots(figsize=(8, 3.8))
    has_clip = False

    for i, shot in enumerate(SHOTS):
        raw     = [get_cv(data, model, t, shot) for t in tasks]
        display = []
        for v in raw:
            if v is None:
                display.append(0)
            elif v > CLIP:
                display.append(CLIP)
                has_clip = True
            else:
                display.append(v)

        bars = ax.bar(
            x + (i - 1) * width, display, width,
            label=f"{shot}-shot",
            color=colors[shot], alpha=0.85,
            edgecolor="white", linewidth=0.5,
        )
        for bar, orig, disp in zip(bars, raw, display):
            if orig is None or orig == 0:
                continue
            lbl  = f"{orig:.0f}↑" if orig > CLIP else f"{orig:.1f}"
            tcol = "red" if orig > CLIP else "black"
            ax.text(bar.get_x() + bar.get_width() / 2,
                    disp + 0.15, lbl,
                    ha="center", va="bottom", fontsize=6.5, color=tcol)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [TASK_LABELS_SHORT.get(t, t) for t in tasks],
        rotation=20 if n > 5 else 0, ha="right" if n > 5 else "center",
    )
    ax.set_ylabel("CV (%)")

    all_vals = [get_cv(data, model, t, s) for t in tasks for s in SHOTS
                if get_cv(data, model, t, s) is not None]
    ymax = CLIP + 2 if has_clip else (max(all_vals) * 1.25 + 0.5 if all_vals else 15)
    ax.set_ylim(0, ymax)

    if has_clip:
        ax.axhline(y=CLIP, color="gray", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.text(n - 0.5, CLIP + 0.25, "clip limit", fontsize=7, color="gray", ha="right")

    ax.legend(loc="upper right", framealpha=0.85, ncol=3)
    plt.tight_layout()
    save(fig, name, out_dir)


# ── Figure 1: Mean CV by shot level ──────────────────────────────────────────
def fig1_cv_by_shot(data: dict, out_dir: Path):
    model_cvs = {}
    for model in MODELS:
        cvs = {}
        for shot in SHOTS:
            vals = [get_cv(data, model, t, shot) for t in TASK_ORDER
                    if get_cv(data, model, t, shot) is not None]
            cvs[shot] = round(sum(vals) / len(vals), 2) if vals else None
        model_cvs[model] = cvs

    pooled = {}
    for shot in SHOTS:
        all_cv = [get_cv(data, m, t, shot)
                  for m in MODELS for t in TASK_ORDER
                  if get_cv(data, m, t, shot) is not None]
        pooled[shot] = round(sum(all_cv) / len(all_cv), 2) if all_cv else None

    fig, ax = plt.subplots(figsize=(6, 4))
    x       = np.arange(3)
    width   = 0.2
    offsets = [-1.5, -0.5, 0.5, 1.5]

    for i, (model, cvs) in enumerate(model_cvs.items()):
        vals = [cvs.get(s) for s in SHOTS]
        bars = ax.bar(x + offsets[i] * width, vals, width,
                      label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model], alpha=0.85,
                      edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v is not None:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        v + 0.06, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7)

    pooled_vals = [pooled.get(s) for s in SHOTS]
    ax.plot(x, pooled_vals, "k--", linewidth=1.8, marker="D",
            markersize=5, label="Pooled mean", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(["0-shot", "3-shot", "5-shot"])
    ax.set_ylabel("Mean CV (%)")
    ax.set_ylim(0, max(v for v in sum([list(cv.values()) for cv in model_cvs.values()], [])
                       if v is not None) * 1.3 + 0.2)
    ax.legend(loc="upper right", framealpha=0.85, fontsize=8)
    plt.tight_layout()
    save(fig, "fig1_cv_by_shot", out_dir)


# ── Figure 2: Accuracy heatmap ────────────────────────────────────────────────
def fig2_accuracy_heatmap(data: dict, out_dir: Path):
    mat = np.zeros((len(MODELS), len(PARAPHRASE_TYPES)))
    for i, model in enumerate(MODELS):
        for j, ptype in enumerate(PARAPHRASE_TYPES):
            vals = []
            for short in TASK_ORDER:
                for shot in SHOTS:
                    v = data[model][short][shot].get(ptype)
                    if v is not None:
                        vals.append(v)
            mat[i, j] = round(sum(vals) / len(vals), 1) if vals else 0

    fig, ax = plt.subplots(figsize=(6.5, 3))
    im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                   vmin=mat.min() - 2, vmax=mat.max() + 2)
    ax.set_xticks(range(5))
    ax.set_xticklabels(PTYPES_DISPLAY, rotation=20, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels([MODEL_LABELS[m] for m in MODELS])
    for i in range(4):
        for j in range(5):
            v = mat[i, j]
            color = "white" if v > mat.mean() + 2 else "black"
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Mean Accuracy (%)", fontsize=9)
    plt.tight_layout()
    save(fig, "fig2_accuracy_heatmap", out_dir)


# ── Figure 3: Qwen SocialIQA sensitivity ─────────────────────────────────────
def fig3_siqa_sensitivity(data: dict, out_dir: Path):
    shot_colors = ["#E53935", "#43A047", "#1E88E5"]
    shot_labels = [f"{s}-shot  (CV={get_cv(data, 'qwen', 'siqa', s):.1f}%)"
                   if get_cv(data, "qwen", "siqa", s) is not None
                   else f"{s}-shot" for s in SHOTS]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(5)
    width = 0.25

    for i, (shot, col, lbl) in enumerate(zip(SHOTS, shot_colors, shot_labels)):
        vals = [data["qwen"]["siqa"][shot].get(p) for p in PARAPHRASE_TYPES]
        vals = [v if v is not None else 0 for v in vals]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lbl,
                      color=col, alpha=0.85, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    v + 0.8, str(int(v)),
                    ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(PTYPES_DISPLAY)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper right", framealpha=0.8)
    ax.axhline(y=50, color="gray", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.text(4.5, 51, "Random\nbaseline", ha="right", fontsize=7.5, color="gray")
    plt.tight_layout()
    save(fig, "fig3_siqa_sensitivity", out_dir)


# ── Figure 5: Paraphrase type win counts ─────────────────────────────────────
def fig5_ptype_wins(data: dict, out_dir: Path):
    win_counts = {model: Counter() for model in MODELS}
    for model in MODELS:
        for short in TASK_ORDER:
            for shot in SHOTS:
                vals = [data[model][short][shot].get(p) for p in PARAPHRASE_TYPES]
                present = [v for v in vals if v is not None]
                if not present:
                    continue
                best = max(present)
                for p, v in zip(PARAPHRASE_TYPES, vals):
                    if v == best:
                        win_counts[model][p] += 1

    fig, ax = plt.subplots(figsize=(6.5, 4))
    x       = np.arange(len(MODELS))
    bottoms = np.zeros(len(MODELS))

    for j, (ptype, color) in enumerate(zip(PARAPHRASE_TYPES, PTYPE_COLORS)):
        vals = [win_counts[m][ptype] for m in MODELS]
        ax.bar(x, vals, bottom=bottoms, label=ptype,
               color=color, alpha=0.85, edgecolor="white", linewidth=0.8)
        for i, (v, b) in enumerate(zip(vals, bottoms)):
            if v > 1:
                ax.text(i, b + v / 2, str(v),
                        ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        bottoms += np.array(vals)

    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS], rotation=10)
    ax.set_ylabel("Number of best-accuracy conditions")
    ax.legend(title="Paraphrase type",
              bbox_to_anchor=(1.01, 1), loc="upper left", framealpha=0.85)
    plt.tight_layout()
    save(fig, "fig5_ptype_wins", out_dir)


# ── Figure 6: Accuracy trend across shot levels ───────────────────────────────
def fig6_accuracy_trend(data: dict, out_dir: Path):
    markers = ["o", "s", "^", "D"]
    fig, ax = plt.subplots(figsize=(5.5, 4))

    for (model, marker) in zip(MODELS, markers):
        accs = []
        for shot in SHOTS:
            vals = [get_mean(data, model, t, shot) for t in TASK_ORDER
                    if get_mean(data, model, t, shot) is not None]
            accs.append(round(sum(vals) / len(vals), 1) if vals else None)

        ax.plot(SHOTS, accs, marker=marker, linewidth=2, markersize=7,
                color=MODEL_COLORS[model], label=MODEL_LABELS[model])
        for shot, acc in zip(SHOTS, accs):
            if acc is not None:
                ax.annotate(f"{acc}", xy=(shot, acc),
                            xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=7.5, color=MODEL_COLORS[model])

    ax.set_xticks(SHOTS)
    ax.set_xticklabels(["0-shot", "3-shot", "5-shot"])
    ax.set_ylabel("Mean Accuracy (%)")
    ax.legend(loc="lower right", framealpha=0.8)
    plt.tight_layout()
    save(fig, "fig6_accuracy_trend", out_dir)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    data    = load_data()
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    print("Generating figures...\n")

    # Per-model CV figures
    all_tasks = TASK_ORDER
    fig_cv_per_model(data, "phi3",    all_tasks, out_dir, "figA_cv_phi3")
    fig_cv_per_model(data, "mistral", all_tasks, out_dir, "figB_cv_mistral")
    fig_cv_per_model(data, "falcon",  all_tasks, out_dir, "figC_cv_falcon")
    fig_cv_per_model(data, "qwen",    all_tasks, out_dir, "figD_cv_qwen")

    # Main figures
    fig1_cv_by_shot(data, out_dir)
    fig2_accuracy_heatmap(data, out_dir)
    fig3_siqa_sensitivity(data, out_dir)
    fig5_ptype_wins(data, out_dir)
    fig6_accuracy_trend(data, out_dir)

    print(f"\nAll figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
