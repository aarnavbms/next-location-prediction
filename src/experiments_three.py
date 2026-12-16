"""
The three-model comparison: Markov is built into every model instead of standing alone.

  M1  Bayesian (hierarchical Markov)   crowd + personal Markov transitions with Dirichlet smoothing
  M2  LSTM + Markov                    LSTM with a gated copy head whose fifth feature is the crowd Markov chain
  M3  Ensemble                         log-linear blend of M1, M2 and the first-order Markov chain

Same leak-free protocol as experiments.py: fit on TRAIN and tune on VALIDATION, then refit on TRAIN+VAL and
evaluate once on TEST. The Bayesian and Markov hyper-parameters are the ones experiments.py already tuned on
the same split (those models are unchanged), so only the LSTM and the ensemble weights are tuned here.

Outputs in outputs/results/<city>/three/:
  metrics.csv      accuracy, precision, recall at K = 5, 10, 20, AUC, MRR, Acc@1 (kept for reference)
  roc.json         ROC curve per model (rule: "predict the top k"), with AUC
  test_ranks.pkl   rank of the true venue per test check-in, per model (+ context columns)
  test_top20.npz   each model's top 20 per test check-in
  lstm_test.pkl    the refitted LSTM + Markov weights (for the website)
  hyperparameters.json, lstm_history_val.csv

    python experiments_three.py --city NYC
"""
import argparse
import itertools
import json
import pickle
import time

import numpy as np
import pandas as pd

from config import RES_DIR, SEED
from metrics import true_rank, metrics_from_ranks, mrr, prf_at_k, roc_from_ranks
from models.common import Data, Split
from models.count_models import Markov1, BayesianHierarchicalMarkov
from models.lstm_numpy import LSTMNextLoc
from models.ranker import MarkovEnsemble

LSTM_CFG = dict(dropout=0.5, lr=2e-3, epochs=30)
KS = (5, 10, 20)
NAMES = {"bayes": "Bayesian (hierarchical Markov)", "lstm": "LSTM + Markov", "ens": "Ensemble (LSTM + Bayesian + Markov)"}


def weight_grid(step=0.1):
    vals = np.round(np.arange(0, 1 + 1e-9, step), 2)
    return [(a, b, round(1 - a - b, 2) + 0.0) for a, b in itertools.product(vals, vals) if a + b <= 1 + 1e-9]


def main(city, stage="all"):
    T0 = time.time()
    out = RES_DIR / city / "three"
    out.mkdir(parents=True, exist_ok=True)
    d = Data(city)
    old = json.load(open(RES_DIR / city / "hyperparameters.json"))["hyperparameters"]
    hp = {k: old[k] for k in ("bhm_alpha", "bhm_beta", "bhm_gamma", "bhm_tau", "bhm_w", "markov_lam")}
    print(f"[{city}] {d.V} venues, {len(d.inst):,} instances; reusing tuned Bayesian/Markov settings {hp}", flush=True)

    def make(split):
        bhm = BayesianHierarchicalMarkov(hp["bhm_alpha"], hp["bhm_beta"], hp["bhm_gamma"], hp["bhm_tau"], hp["bhm_w"]).fit(split)
        mk = Markov1(hp["markov_lam"]).fit(split)
        return bhm, mk

    # ------------------------------------------------------------------ stage 1: train / validation
    s1 = out / "stage1.json"
    if stage == "test":
        hp.update(json.load(open(s1)))
        best_w = (hp["ensemble_w"]["lstm"], hp["ensemble_w"]["bayes"], hp["ensemble_w"]["markov"])
        return stage2(city, d, out, hp, make, best_w, T0)
    sv = Split(d, ["train"], "val")
    bhm_v, mk_v = make(sv)
    t0 = time.time()
    lstm_v = LSTMNextLoc(seed=SEED, markov=True, **LSTM_CFG).fit(sv, val_split=sv, patience=4)
    hp["lstm_best_epoch"] = lstm_v.best_epoch
    hp["lstm_val_seconds"] = round(time.time() - t0, 1)
    pd.DataFrame(lstm_v.history).to_csv(out / "lstm_history_val.csv", index=False)
    idx = np.sort(np.random.default_rng(1).choice(len(sv.eval_inst), min(3000, len(sv.eval_inst)), replace=False))
    ens_v = MarkovEnsemble(lstm_v, bhm_v, mk_v)
    logs = ens_v.logs(sv, idx)
    scores = {w: mrr(MarkovEnsemble.combine(logs, w), sv.y[idx]) for w in weight_grid()}
    best_w = max(scores, key=scores.get)
    hp["ensemble_w"] = dict(lstm=best_w[0], bayes=best_w[1], markov=best_w[2])
    hp["ensemble_val_mrr"] = round(scores[best_w], 4)
    hp["val_mrr"] = {NAMES["bayes"]: round(mrr(bhm_v.predict(sv, idx), sv.y[idx]), 4),
                     NAMES["lstm"]: round(mrr(lstm_v.predict(sv, idx), sv.y[idx]), 4),
                     NAMES["ens"]: hp["ensemble_val_mrr"]}
    print(f"  LSTM+Markov best epoch {lstm_v.best_epoch}; ensemble weights {hp['ensemble_w']}; val MRR {hp['val_mrr']}",
          flush=True)
    json.dump(hp, open(s1, "w"), indent=2, default=float)
    if stage == "val":
        return
    return stage2(city, d, out, hp, make, best_w, T0)


def stage2(city, d, out, hp, make, best_w, T0):
    # ------------------------------------------------------------------ stage 2: refit, test once
    st = Split(d, ["train", "val"], "test")
    bhm_t, mk_t = make(st)
    t0 = time.time()
    lstm_t = LSTMNextLoc(seed=SEED, markov=True, **LSTM_CFG).fit(st, epochs=hp["lstm_best_epoch"],
                                                                  sched_epochs=LSTM_CFG["epochs"])
    hp["lstm_test_seconds"] = round(time.time() - t0, 1)
    with open(out / "lstm_test.pkl", "wb") as f:
        pickle.dump(dict(p=lstm_t.p, cfg=lstm_t.cfg, copy_tau=lstm_t.copy_tau, markov=True), f)

    w = best_w
    ranks = {k: [] for k in NAMES}
    tops = {k: [] for k in NAMES}
    for bidx in st.batches(500):
        lg = [np.log(m.predict(st, bidx) + 1e-9) for m in (lstm_t, bhm_t, mk_t)]
        P = {"lstm": np.exp(lg[0]), "bayes": np.exp(lg[1]), "ens": MarkovEnsemble.combine(lg, w)}
        for k, Pk in P.items():
            ranks[k].append(true_rank(Pk, st.y[bidx]))
            tops[k].append(np.argsort(-Pk, axis=1)[:, :20].astype(np.int32))
    ranks = {k: np.concatenate(v) for k, v in ranks.items()}
    tops = {k: np.concatenate(v) for k, v in tops.items()}

    rows, roc = [], {}
    for k, name in NAMES.items():
        m = metrics_from_ranks(ranks[k])
        row = dict(model=name)
        for K in KS:
            prf = prf_at_k(tops[k], st.y, d.V, K)
            row.update({f"Accuracy@{K}": prf["accuracy"], f"Precision@{K}": prf["precision"],
                        f"Recall@{K}": prf["recall"]})
        rc = roc_from_ranks(ranks[k], d.V)
        row.update(AUC=rc["auc"], MRR=m["MRR"], **{"Acc@1 (reference)": m["Acc@1"]})
        rows.append(row)
        roc[name] = rc
        print(f"  {name:38s} " + " ".join(f"@{K}: A={row[f'Accuracy@{K}']:.3f} P={row[f'Precision@{K}']:.3f} "
                                          f"R={row[f'Recall@{K}']:.3f}" for K in KS) + f" AUC={rc['auc']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    json.dump(dict(V=d.V, n_test=int(len(st.y)), models=roc), open(out / "roc.json", "w"))

    res = st.eval_inst[["u", "prev_v", "target_v", "hour", "dow", "weekend", "t", "revisit", "cold_user"]].copy()
    for k, name in NAMES.items():
        res[f"rank::{name}"] = ranks[k]
    res.to_pickle(out / "test_ranks.pkl")
    np.savez_compressed(out / "test_top20.npz", **{NAMES[k]: v for k, v in tops.items()})
    hp["runtime_min"] = round((time.time() - T0) / 60, 1)
    json.dump(hp, open(out / "hyperparameters.json", "w"), indent=2, default=lambda x: None if x is None else float(x))
    print(f"[{city}] done in {hp['runtime_min']} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "val", "test"])
    a = ap.parse_args()
    main(a.city, a.stage)
