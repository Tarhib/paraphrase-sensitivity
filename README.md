# Paraphrase Sensitivity in Zero-Shot vs Few-Shot Prompting

> CAP 6640 NLP — Tarhib Al Azad  
> Extending [Wahle et al. (2024)](https://arxiv.org/abs/2406.19898) — EMNLP 2024

## Overview

This project examines how paraphrasing affects prompt effectiveness across zero-shot, 3-shot, and 5-shot settings across four open-weight LLMs and nine NLP classification tasks. We address two central questions:

1. **RQ1** — Does the effectiveness of paraphrased prompts differ between zero-shot and few-shot settings?
2. **RQ2** — Are LLMs more sensitive to paraphrase variations when fewer examples are available?

Sensitivity is measured using the **Coefficient of Variation (CV)** across five paraphrase types per task–model–shot condition.

---

## Repository Structure

```
paraphrase-sensitivity/
│
├── README.md                   # This file
├── requirements.txt            # Python dependencies
│
├── src/
│   ├── download_data.py        # Download & prepare SNI tasks
│   ├── generate_paraphrases.py # Build 5 instruction variants per task
│   ├── run_inference.py        # Run LLM inference (all models, all shots)
│   ├── evaluate.py             # Compute accuracy, F1, CV
│   └── visualize.py            # Generate all paper figures
│
├── data/
│   └── tasks/                  # Downloaded SNI task files (auto-created)
│
├── results/                    # JSON output files per model/shot
│   ├── phi3_shot0.json
│   ├── phi3_shot3.json
│   ├── phi3_shot5.json
│   ├── mistral_shot0.json
│   ├── mistral_shot3.json
│   ├── mistral_shot5.json
│   ├── falcon_shot0.json
│   ├── falcon_shot3.json
│   ├── falcon_shot5.json
│   ├── qwen_shot0.json
│   ├── qwen_shot3.json
│   └── qwen_shot5.json
│
└── figures/                    # Generated plots (auto-created)
    ├── figA_cv_phi3.png
    ├── figB_cv_mistral.png
    ├── figC_cv_falcon.png
    ├── figD_cv_qwen.png
    ├── fig1_cv_by_shot.png
    ├── fig2_accuracy_heatmap.png
    ├── fig3_siqa_sensitivity.png
    ├── fig5_ptype_wins.png
    └── fig6_accuracy_trend.png
```

---

## Models

| Model | Size | HuggingFace ID |
|-------|------|----------------|
| Phi-3-mini | 3.8B | `microsoft/Phi-3-mini-4k-instruct` |
| Mistral-7B | 7B | `mistralai/Mistral-7B-Instruct-v0.1` |
| Falcon-7B | 7B | `tiiuae/falcon-7b-instruct` |
| Qwen2.5-1.5B | 1.5B | `Qwen/Qwen2.5-1.5B-Instruct` |

---

## Tasks (SuperNatural Instructions)

| Task ID | Short | Family |
|---------|-------|--------|
| task363 | sst2 | Sentiment |
| task475 | yelp | Sentiment |
| task1285 | kpa | Topic |
| task1388 | cb | NLI |
| task199 | mnli | NLI |
| task380 | boolq | Reading |
| task386 | irony | Pragmatics |
| task384 | siqa | Commonsense |
| task050 | multirc | QA |

---

## Paraphrase Types

| Type | Description |
|------|-------------|
| `baseline` | Original instruction unchanged |
| `morphological` | Modal verb and verb-form substitution |
| `lexical` | Content word synonym replacement |
| `syntactic` | Grammatical structure reordering |
| `discourse` | Explicit framing + output-format guidance |

---

## Setup

```bash
git clone https://github.com/<your-username>/paraphrase-sensitivity.git
cd paraphrase-sensitivity
pip install -r requirements.txt
```

**Recommended**: Google Colab A100 GPU or equivalent (≥40GB VRAM for 7B models in 16-bit).

---

## Usage

### Step 1 — Download data
```bash
python src/download_data.py
```
Downloads all 9 SNI task files into `data/tasks/`.

### Step 2 — Generate paraphrases
```bash
python src/generate_paraphrases.py
```
Builds 5 instruction variants for each task and saves to `data/paraphrases.json`.

### Step 3 — Run inference
```bash
# Single model, single shot level
python src/run_inference.py --model phi3 --shot 0
python src/run_inference.py --model phi3 --shot 3
python src/run_inference.py --model phi3 --shot 5

# All models, all shots (long — run on GPU)
python src/run_inference.py --model all --shot all
```

Supported model names: `phi3`, `mistral`, `falcon`, `qwen`  
Supported shot values: `0`, `3`, `5`, `all`

Results saved to `results/<model>_shot<k>.json`.

### Step 4 — Evaluate
```bash
python src/evaluate.py
```
Prints accuracy, F1, and CV per task/model/shot. Outputs summary table to terminal.

### Step 5 — Generate figures
```bash
python src/visualize.py
```
Saves all figures to `figures/`.

---

## Result Format

Each result JSON file is a list of records:

```json
[
  {
    "task": "task363_sst2_polarity_classification",
    "short": "sst2",
    "family": "sentiment",
    "model": "phi3",
    "shot": 0,
    "paraphrase_type": "baseline",
    "accuracy": 91.0,
    "f1": 90.98,
    "n_test": 100
  },
  ...
]
```

---

## Citation


```bibtex
@inproceedings{wahle2024paraphrase,
  title     = {Paraphrase Types Elicit Prompt Engineering Capabilities},
  author    = {Wahle, Jan Philip and Ruas, Terry and Xu, Yang and Gipp, Bela},
  booktitle = {Proceedings of EMNLP 2024},
  pages     = {11004--11033},
  year      = {2024}
}
```

---

## License

MIT
