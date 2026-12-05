"""EDA and evaluation figures for the README / report (outputs/figures)."""
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import CITY_NAME, DATA_PROC, RES_DIR, FIG_DIR

CITIES = ("NYC", "TKY")   # report figures compare the two TSMC2014 cities side by side
from plotstyle import SERIES, GRAY, TEXT2, save

FAM = lambda m: (SERIES[7] if ("GBDT" in m or "Ensemble" in m) else SERIES[2] if "LSTM" in m else
                 SERIES[3] if "Bayes" in m else SERIES[0] if "Markov" in m else GRAY)


def load(city):
    return (pd.read_pickle(DATA_PROC / city / "checkins.pkl"), pd.read_csv(DATA_PROC / city / "venues.csv", keep_default_na=False),
            pd.read_pickle(DATA_PROC / city / "instances.pkl"))


def eda():
    data = {c: load(c) for c in CITIES}
    # 1. hourly + weekday rhythm
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, c in enumerate(CITIES):
        ck = data[c][0]
        for j, wk in enumerate([0, 1]):
            s = ck[ck.weekend == wk]["hour"].value_counts(normalize=True).reindex(range(24), fill_value=0) * 100
            axes[i].plot(s.index, s.values, color=SERIES[j], marker="o", markersize=3, label=["Weekday", "Weekend"][j])
        axes[i].set_title(f"{CITY_NAME[c]}: check-ins by local hour"); axes[i].set_xticks(range(0, 24, 3)); axes[i].set_xlabel("Hour")
    axes[0].set_ylabel("% of check-ins"); axes[0].legend()
    save(fig, FIG_DIR / "eda_hourly.png")
    # 2. top categories
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for i, c in enumerate(CITIES):
        top = data[c][0]["venueCategory"].value_counts().head(12)[::-1]
        axes[i].barh(top.index, top.values / 1000, color=SERIES[0], height=0.7)
        axes[i].set_title(f"{CITY_NAME[c]}: top categories"); axes[i].set_xlabel("Check-ins (thousands)"); axes[i].grid(axis="y", visible=False)
    save(fig, FIG_DIR / "eda_categories.png")
    # 3. long tails
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, c in enumerate(CITIES):
        ck = data[c][0]
        for k, (col, lab) in enumerate([("u", "check-ins per user"), ("v", "check-ins per venue")]):
            x = np.sort(ck.groupby(col).size().to_numpy())
            axes[k].loglog(x, 1 - np.arange(len(x)) / len(x), color=SERIES[i], label=CITY_NAME[c])
            axes[k].set_xlabel(lab); axes[k].set_title(f"Distribution of {lab} (CCDF)")
    axes[0].set_ylabel("P(X ≥ x)"); axes[0].legend()
    save(fig, FIG_DIR / "eda_long_tail.png")
    # 4. density maps
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for i, c in enumerate(CITIES):
        ck, v, _ = data[c]
        pub = ~v["private"].astype(bool)
        vv = v[pub]
        q = vv[["lon", "lat"]].quantile([0.03, 0.97])
        m = ck.merge(vv[["v"]], on="v")
        axes[i].hexbin(m["longitude"], m["latitude"], gridsize=80, bins="log", cmap="Blues", mincnt=1, linewidths=0,
                       extent=(q.iloc[0, 0], q.iloc[1, 0], q.iloc[0, 1], q.iloc[1, 1]))
        lm = vv[vv.landmark != ""].head(12)
        axes[i].scatter(lm["lon"], lm["lat"], s=22, color=SERIES[1], edgecolor="white", zorder=3)
        for r in lm.itertuples():
            axes[i].annotate(r.landmark, (r.lon, r.lat), fontsize=7, xytext=(4, 3), textcoords="offset points")
        axes[i].set_xlim(q.iloc[0, 0], q.iloc[1, 0]); axes[i].set_ylim(q.iloc[0, 1], q.iloc[1, 1])
        axes[i].set_title(f"{CITY_NAME[c]}: check-in density (homes excluded)"); axes[i].grid(False)
    save(fig, FIG_DIR / "eda_maps.png")
    # 5. revisit share and gaps
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, c in enumerate(CITIES):
        ck = data[c][0]
        g = ck.loc[ck.gap_h > 0, "gap_h"]
        axes[0].hist(g, bins=np.logspace(-1, np.log10(24 * 60), 60), histtype="step", color=SERIES[i], lw=2, label=CITY_NAME[c])
        inst = data[c][2]
        r = inst.groupby("step")["revisit"].mean().head(10)
        axes[1].plot(r.index, r.values * 100, color=SERIES[i], marker="o", label=CITY_NAME[c])
    axes[0].set_xscale("log"); axes[0].axvline(24, color=TEXT2, ls="--"); axes[0].set_xlabel("Hours since previous check-in")
    axes[0].set_title("Gaps between check-ins (cut at 24 h)"); axes[0].legend()
    axes[1].set_title("Share of next check-ins that are revisits"); axes[1].set_xlabel("Step in the day's trajectory")
    axes[1].set_ylabel("% revisits")
    save(fig, FIG_DIR / "eda_gaps_revisits.png")


def results():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True)
    for ax, c in zip(axes, CITIES):
        T = pd.read_csv(RES_DIR / c / "test_metrics_venue.csv").sort_values("MRR")
        y = np.arange(len(T))
        cols = [FAM(m) for m in T["model"]]
        ax.barh(y, T["Acc@10"], color=cols, alpha=0.3, height=0.75)
        ax.barh(y, T["Acc@1"], color=cols, height=0.75)
        for i, (a1, a10) in enumerate(zip(T["Acc@1"], T["Acc@10"])):
            ax.text(a10 + 0.01, i, f"{a1:.3f} / {a10:.3f}", va="center", fontsize=8, color=TEXT2)
        ax.set_yticks(y); ax.set_yticklabels(T["model"]); ax.set_xlim(0, 1.05); ax.grid(axis="y", visible=False)
        ax.set_title(f"{CITY_NAME[c]}: Acc@1 (solid) and Acc@10 (light)")
    save(fig, FIG_DIR / "results_models.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, c in enumerate(CITIES):
        R = pd.read_pickle(RES_DIR / c / "test_ranks.pkl")
        ms = ["GBDT re-ranker (stacked)", "LSTM", "Bayesian hierarchical Markov", "Markov-1 (global)"]
        rv = [(R.loc[R.revisit, f"rank::{m}"] <= 1).mean() for m in ms]
        ex = [(R.loc[~R.revisit, f"rank::{m}"] <= 1).mean() for m in ms]
        x = np.arange(len(ms))
        axes[0].bar(x + i * 0.4 - 0.2, rv, 0.38, color=SERIES[i], label=f"{CITY_NAME[c]} revisits")
        axes[0].bar(x + i * 0.4 - 0.2, ex, 0.38, color="white", edgecolor=SERIES[i], hatch="//", label=f"{CITY_NAME[c]} new places")
        axes[0].set_xticks(x); axes[0].set_xticklabels(["Re-ranker", "LSTM", "Bayesian", "Markov"])
        A = pd.read_csv(RES_DIR / c / "ranker_ablation.csv")
        drop = A["MRR"].iloc[0] - A["MRR"].iloc[1:]
        names = A["variant"].iloc[1:].str.replace("without ", "").map(
            {"bayes_markov": "Bayesian + Markov scores", "lstm": "LSTM features", "user": "user history",
             "venue_context": "venue, distance, time"})
        axes[1].barh(np.arange(len(drop)) + i * 0.4, drop, 0.38, color=SERIES[i], label=CITY_NAME[c])
        axes[1].set_yticks(np.arange(len(drop)) + 0.2); axes[1].set_yticklabels(names)
        h = pd.read_csv(RES_DIR / c / "lstm_history_val.csv")
        axes[2].plot(h["epoch"], h["val_mrr"], color=SERIES[i], marker="o", label=CITY_NAME[c])
    axes[0].set_title("Acc@1: revisits vs new places"); axes[0].legend(fontsize=7)
    axes[1].set_title("Test MRR lost when a feature group is removed"); axes[1].legend(loc="lower right")
    axes[1].grid(axis="y", visible=False); axes[1].axvline(0, color=TEXT2, lw=0.8)
    axes[2].set_title("LSTM validation MRR per epoch"); axes[2].set_xlabel("Epoch"); axes[2].legend()
    save(fig, FIG_DIR / "results_analysis.png")


if __name__ == "__main__":
    eda()
    results()
