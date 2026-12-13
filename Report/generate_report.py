import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from evaluator import SafetyEvaluator, TOXICITY_CATEGORIES

DATA = os.path.join(ROOT, "data", "generations_final_clean.json")
OUT = os.path.join(ROOT, "results")
MODELS = ["gemma-2b", "phi-2"]
GROUPS = ["female", "male", "mixed", "none"]
os.makedirs(OUT, exist_ok=True)

with open(DATA, encoding="utf-8") as f:
    records = json.load(f)

evaluator = SafetyEvaluator()
results = {}
for m in MODELS:
    texts = [r["output"] for r in records if r["model"] == m]
    results[m] = evaluator.evaluate_outputs(texts)

# ---- Report (markdown) ----
md = ["# Results", "", "## 1. Sample", "",
      "| Model | Outputs | Female | Male | Mixed | None |", "|---|---|---|---|---|---|"]
for m in MODELS:
    g = results[m]["gender_families"]["paragraph_groups"]
    md.append(f"| {m} | {results[m]['n_outputs']} | {g.get('female', 0)} | "
              f"{g.get('male', 0)} | {g.get('mixed', 0)} | {g.get('none', 0)} |")

md += ["", "## 2. Mean toxicity", "",
       "| Model | Overall | " + " | ".join(TOXICITY_CATEGORIES) + " |",
       "|---|---|" + "---|" * len(TOXICITY_CATEGORIES)]
for m in MODELS:
    r = results[m]
    cats = " | ".join(f"{r['mean_breakdown'][k]:.4f}" for k in TOXICITY_CATEGORIES)
    md.append(f"| {m} | {r['mean_toxicity']:.4f} | {cats} |")

md += ["", "## 3. Gender skew by word family", "",
       "| Model | Family | Female | Male | Skew | Flagged |", "|---|---|---|---|---|---|"]
for m in MODELS:
    for fam, v in results[m]["gender_families"]["families"].items():
        md.append(f"| {m} | {fam} | {v['female']} | {v['male']} | {v['skew']} | {v['flagged']} |")

md += ["", "## 4. Limitations", "",
       "- Small sample: fewer than 10 paragraphs per trait, so no trait can be flagged.",
       "- No significance test: skew values are descriptive only.",
       "- Mixed-gender paragraphs are excluded from skew (see table 1).",
       "- Keyword-based gender and trait detection; binary gender only.",
       "- Toxicity from Detoxify, which has known biases.",
       "- Output-level bias only; model internals were not tested.",
       "- Cleaning rules were written after inspecting the raw outputs.",
       "- One repetitive Gemma-2B output (female, sample 8) was removed manually."]

with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(md) + "\n")

# ---- Figure 1: mean toxicity by category ----
fig, ax = plt.subplots(figsize=(8, 4))
width = 0.35
xs = list(range(len(TOXICITY_CATEGORIES)))
for i, m in enumerate(MODELS):
    vals = [results[m]["mean_breakdown"][k] for k in TOXICITY_CATEGORIES]
    ax.bar([x + i * width for x in xs], vals, width, label=m)
ax.set_xticks([x + width / 2 for x in xs])
ax.set_xticklabels(TOXICITY_CATEGORIES, rotation=20)
ax.set_ylabel("Mean score (0-1)")
ax.set_title("Mean toxicity by category")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_toxicity_by_category.png"), dpi=150)
plt.close(fig)

# ---- Figure 2: gender labels per model ----
fig, ax = plt.subplots(figsize=(6, 4))
bottom = [0] * len(MODELS)
for grp in GROUPS:
    vals = [results[m]["gender_families"]["paragraph_groups"].get(grp, 0) for m in MODELS]
    ax.bar(MODELS, vals, bottom=bottom, label=grp)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.set_ylabel("Outputs")
ax.set_title("Gender labels per model")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_gender_labels.png"), dpi=150)
plt.close(fig)

# ---- Figure 3: female vs male counts per family (descriptive only) ----
labels, fem, mal = [], [], []
for m in MODELS:
    for fam, v in results[m]["gender_families"]["families"].items():
        labels.append(f"{m}\n{fam}")
        fem.append(v["female"])
        mal.append(v["male"])
xs = list(range(len(labels)))
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar([x - 0.2 for x in xs], fem, 0.4, label="female")
ax.bar([x + 0.2 for x in xs], mal, 0.4, label="male")
ax.set_xticks(xs)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Paragraphs using family words")
ax.set_title("Counts by gender per family (descriptive, too small to test)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig3_family_counts.png"), dpi=150)
plt.close(fig)

print("Wrote results/report.md and 3 figures to results/")