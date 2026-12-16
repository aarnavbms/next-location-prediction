"""Figures for the three-model comparison (report): metrics bars, ROC per city, ROC across cities.

    python figures_three.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RES_DIR, ROOT

FIG = ROOT / "outputs" / "figures"
CITIES = [("NYC", "New York"), ("TKY", "Tokyo"), ("BLR", "Bangalore")]
B, L, E = "Bayesian (hierarchical Markov)", "LSTM + Markov", "Ensemble (LSTM + Bayesian + Markov)"
MODELS = [B, L, E]
SHORT = {B: "M1 Bayesian (Markov)", L: "M2 LSTM + Markov", E: "M3 Ensemble"}
MCOL = {B: "#C9962A", L: "#4F7A58", E: "#A9562F"}
CCOL = {"NYC": "#A9562F", "TKY": "#3F6390", "BLR": "#C9962A"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8C7B62", "axes.labelcolor": "#2C2218", "xtick.color": "#5A4A3A",
                     "ytick.color": "#5A4A3A", "axes.grid": True, "grid.color": "#E2D8C4", "grid.linewidth": 0.8})


def load(c):
    d = RES_DIR / c / "three"
    return pd.read_csv(d / "metrics.csv").set_index("model"), json.load(open(d / "roc.json"))


def metrics_fig():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (c, name) in zip(axes, CITIES):
        met, _ = load(c)
        xs = range(3)
        for i, mo in enumerate(MODELS):
            vals = [met.loc[mo, f"{k}@10"] for k in ("Accuracy", "Precision", "Recall")]
            bars = ax.bar([x + (i - 1) * 0.26 for x in xs], vals, 0.25, color=MCOL[mo], label=SHORT[mo])
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v + 0.012, f"{100 * v:.0f}", ha="center", fontsize=7.5)
        ax.set_xticks(list(xs), ["Accuracy@10", "Precision@10", "Recall@10"])
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score (0 to 1)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "three_metrics.png", dpi=180)
    plt.close(fig)


def roc_city_fig():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    for ax, (c, name) in zip(axes, CITIES):
        _, roc = load(c)
        for mo in MODELS:
            r = roc["models"][mo]
            ax.plot(r["fpr"], r["tpr"], color=MCOL[mo], lw=2.4 if mo == E else 1.8, label=f"{SHORT[mo]} (AUC {r['auc']:.3f})")
        g = np.logspace(-5, 0, 200)      # y = x is a curve on a log x-axis, not a straight line
        ax.plot(g, g, ls="--", color="#8C7B62", lw=1.2, label="Random (AUC 0.5)")
        ax.set_xscale("log")
        ax.set_xlim(1e-5, 1)
        ax.set_ylim(0, 1.0)
        ax.set_title(name, fontsize=11, loc="left")
        ax.set_xlabel("False positive rate (log scale)")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout()
    fig.savefig(FIG / "three_roc_by_city.png", dpi=180)
    plt.close(fig)


def roc_compare_fig():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, log in zip(axes, (False, True)):
        for c, name in CITIES:
            _, roc = load(c)
            r = roc["models"][E]
            fpr, tpr = ([0] + r["fpr"], [0] + r["tpr"]) if not log else (r["fpr"], r["tpr"])
            ax.plot(fpr, tpr, color=CCOL[c], lw=2.2, label=f"{name} (AUC {r['auc']:.3f})")
        if log:
            g = np.logspace(-5, 0, 200)
            ax.plot(g, g, ls="--", color="#8C7B62", lw=1.2)
            ax.set_xscale("log"); ax.set_xlim(1e-5, 1)
            ax.set_xlabel("False positive rate (log scale)"); ax.set_title("Log axis", fontsize=11, loc="left")
        else:
            ax.plot([0, 1], [0, 1], ls="--", color="#8C7B62", lw=1.2, label="Random (AUC 0.5)")
            ax.set_xlim(0, 1)
            ax.set_xlabel("False positive rate"); ax.set_title("Standard axes", fontsize=11, loc="left")
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("True positive rate")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "three_roc_cities.png", dpi=180)
    plt.close(fig)


def segments_fig():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    labels = []
    for j, (c, name) in enumerate(CITIES):
        R = pd.read_pickle(RES_DIR / c / "three" / "test_ranks.pkl")
        for i, mo in enumerate(MODELS):
            v = [(R.loc[R.revisit, f"rank::{mo}"] <= 10).mean(), (R.loc[~R.revisit, f"rank::{mo}"] <= 10).mean()]
            ax.bar([j * 2.6 + i * 0.28, j * 2.6 + 1.1 + i * 0.28], v, 0.26, color=MCOL[mo], label=SHORT[mo] if j == 0 else None)
        labels += [(j * 2.6 + 0.28, f"{name}\nrevisit"), (j * 2.6 + 1.38, f"{name}\nnew place")]
    ax.set_xticks([x for x, _ in labels], [t for _, t in labels], fontsize=8)
    ax.set_ylim(0, 1); ax.set_ylabel("Accuracy@10"); ax.set_title("Revisits vs new places", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right"); ax.grid(axis="x", visible=False)
    ax = axes[1]
    met, _ = load("NYC")
    ks = [5, 10, 20]
    for key, ls in (("Precision", "-"), ("Recall", "--"), ("Accuracy", ":")):
        for mo in MODELS:
            ax.plot(ks, [met.loc[mo, f"{key}@{k}"] for k in ks], ls=ls, color=MCOL[mo], marker="o", ms=3.5, lw=1.6,
                    label=f"{key}" if mo == E else None)
    ax.set_xticks(ks, ["top 5", "top 10", "top 20"]); ax.set_ylim(0, 1)
    ax.set_title("New York: metrics as K grows", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8, title="Line style (colour = model)", title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "three_analysis.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    metrics_fig(); roc_city_fig(); roc_compare_fig(); segments_fig()
    print("wrote three_metrics.png, three_roc_by_city.png, three_roc_cities.png, three_analysis.png")
