"""Fill README.md and INTERVIEW.md from their templates with numbers read from outputs/results."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import CITIES, DATA_PROC, RES_DIR  # noqa: E402

pct = lambda x: f"{100 * x:.1f}%"
K = {}
tables = {}
for c in CITIES:
    log = json.load(open(DATA_PROC / c / "preprocess_log.json"))
    T = pd.read_csv(RES_DIR / c / "test_metrics_venue.csv").set_index("model")
    C = pd.read_csv(RES_DIR / c / "test_metrics_category.csv").set_index("model")
    R = pd.read_pickle(RES_DIR / c / "test_ranks.pkl")
    best = "GBDT re-ranker (stacked)"
    g = R[f"rank::{best}"] <= 1
    K.update({f"{c}_V": f"{log['venues']:,}", f"{c}_NTEST": f"{log['inst_test']:,}", f"{c}_VAL": log["val_start"],
              f"{c}_TEST": log["test_start"], f"{c}_ACC1": pct(T.at[best, "Acc@1"]), f"{c}_ACC10": pct(T.at[best, "Acc@10"]),
              f"{c}_MK": pct(T.at["Markov-1 (global)", "Acc@1"]), f"{c}_BHM": pct(T.at["Bayesian hierarchical Markov", "Acc@1"]),
              f"{c}_LSTM": pct(T.at["LSTM", "Acc@1"]), f"{c}_REV": pct(log["test_revisit_share"]),
              f"{c}_SEG": f"{pct(g[R.revisit].mean())} / {pct(g[~R.revisit].mean())}", f"{c}_CAT": pct(C.at[best, "Acc@1"])})
    tables[c] = T
order = tables["NYC"].sort_values("MRR", ascending=False).index
rows = []
for m in order:
    a, b = tables["NYC"].loc[m], tables["TKY"].loc[m]
    bold = (lambda s: f"**{s}**") if m.startswith("GBDT") else (lambda s: s)
    rows.append("| " + " | ".join([bold(m)] + [bold(f"{x:.3f}") for x in
                (a["Acc@1"], a["Acc@10"], a["MRR"], b["Acc@1"], b["Acc@10"], b["MRR"])]) + " |")
K["RESULTS_TABLE"] = "\n".join(rows)
for name in ("README.md", "INTERVIEW.md"):
    s = (ROOT / "scripts" / "templates" / f"{name}.tmpl").read_text()
    s = re.sub(r"\{([A-Z0-9_]+)\}", lambda m: K.get(m.group(1), m.group(0)), s)
    left = re.findall(r"\{[A-Z0-9_]+\}", s)
    assert not left, f"unfilled placeholders in {name}: {left}"
    (ROOT / name).write_text(s)
    print("wrote", name)
