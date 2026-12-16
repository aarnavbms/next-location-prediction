"""Inserts the three-model results (Markov built into every model) at the top of README.md's results.

    python scripts/readme_three.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CITIES = [("NYC", "New York"), ("TKY", "Tokyo"), ("BLR", "Bangalore")]
MODELS = {"Bayesian (hierarchical Markov)": "M1 Bayesian (hierarchical Markov)", "LSTM + Markov": "M2 LSTM + Markov",
          "Ensemble (LSTM + Bayesian + Markov)": "M3 Ensemble (LSTM + Bayesian + Markov)"}
START, END = "<!-- three-models:start -->", "<!-- three-models:end -->"

lines = [START, "## Results: three models with Markov built in (held-out test period)", "",
         "Markov transitions (how often people move from place A to place B) are not a separate model: they are a level "
         "of the hierarchical Bayesian model, an input of the LSTM (other people's transitions from the current place, "
         "with each user's own transitions removed so training can't see the answer) and a member of the ensemble. "
         "Each model ranks every venue in the city and is scored on the K venues it ranks highest.", "",
         "* **Accuracy@K**: share of test check-ins whose real next venue is in the top K.",
         "* **Recall@K / Precision@K**: per venue, then averaged over venues (macro), like a classification report.",
         "* **AUC**: area under the ROC curve of the rule \"predict the top K\", K = 1 … V; the chance the real venue "
         "is scored above a random wrong one.", "",
         "| City | Model | Acc@5 | Prec@5 | Rec@5 | Acc@10 | Prec@10 | Rec@10 | Acc@20 | Prec@20 | Rec@20 | AUC |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for c, name in CITIES:
    m = pd.read_csv(ROOT / "outputs/results" / c / "three" / "metrics.csv").set_index("model")
    for i, (key, label) in enumerate(MODELS.items()):
        r = m.loc[key]
        cells = [f"{r[f'{x}@{k}']:.3f}" for k in (5, 10, 20) for x in ("Accuracy", "Precision", "Recall")]
        b = "**" if key.startswith("Ensemble") else ""
        lines.append(f"| {name if i == 0 else ''} | {b}{label}{b} | " + " | ".join(cells) + f" | {r['AUC']:.4f} |")
lines += ["", "![ROC curves](outputs/figures/three_roc_by_city.png)", "",
          "Code: `src/experiments_three.py` (training and metrics), `src/figures_three.py` (figures). "
          "The twelve-model comparison below is the earlier experiment, kept for reference.", END, ""]
block = "\n".join(lines)

for path in (ROOT / "README.md", ROOT / "scripts/templates/README.md.tmpl"):
    t = path.read_text()
    if START in t:
        t = t[:t.index(START)] + block + t[t.index(END) + len(END) + 1:]
    else:
        i = t.index("## Results (held-out test period)")
        t = t[:i] + block + "\n" + t[i:]
    t = t.replace("## Results (held-out test period)", "## Earlier experiment: twelve models (held-out test period)")
    path.write_text(t)
print("README updated")
