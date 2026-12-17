"""
Make Markov an active member of the ensemble.

The unconstrained tuning in experiments_three.py set the separate Markov chain's weight to 0 in every city (the
Bayesian model and the LSTM already contain Markov transitions). By design the ensemble should combine all three, so
here its weights are re-tuned on the VALIDATION period with the Markov weight constrained to c >= 0.05 (the smallest weight that keeps it active; larger weights cost
more accuracy, see the report), on a 0.05 grid, and the test
metrics of the ensemble are recomputed once. The Bayesian model and the refitted test LSTM are unchanged (the LSTM
weights are reloaded from lstm_test.pkl), so their test numbers stay as they were.

    python retune_ensemble.py --city NYC
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from config import RES_DIR, SEED
from experiments_three import LSTM_CFG, NAMES, KS, weight_grid
from metrics import true_rank, metrics_from_ranks, mrr, prf_at_k, roc_from_ranks
from models.common import Data, Split
from models.count_models import Markov1, BayesianHierarchicalMarkov
from models.lstm_numpy import LSTMNextLoc
from models.ranker import MarkovEnsemble

MIN_MARKOV = 0.05


def main(city):
    out = RES_DIR / city / "three"
    hp = json.load(open(out / "hyperparameters.json"))
    d = Data(city)

    def make(split):
        bhm = BayesianHierarchicalMarkov(hp["bhm_alpha"], hp["bhm_beta"], hp["bhm_gamma"], hp["bhm_tau"], hp["bhm_w"]).fit(split)
        return bhm, Markov1(hp["markov_lam"]).fit(split)

    # ---- validation: refit the train-only LSTM to its best epoch, then tune weights with c >= MIN_MARKOV
    sv = Split(d, ["train"], "val")
    bhm_v, mk_v = make(sv)
    lstm_v = LSTMNextLoc(seed=SEED, markov=True, **LSTM_CFG).fit(sv, epochs=hp["lstm_best_epoch"],
                                                                  sched_epochs=LSTM_CFG["epochs"])
    idx = np.sort(np.random.default_rng(1).choice(len(sv.eval_inst), min(3000, len(sv.eval_inst)), replace=False))
    logs = MarkovEnsemble(lstm_v, bhm_v, mk_v).logs(sv, idx)
    scores = {w: mrr(MarkovEnsemble.combine(logs, w), sv.y[idx]) for w in weight_grid(0.05)}
    free = max(scores, key=scores.get)
    w = max((k for k in scores if k[2] >= MIN_MARKOV - 1e-9), key=scores.get)
    hp["ensemble_w_unconstrained"] = dict(lstm=free[0], bayes=free[1], markov=free[2], val_mrr=round(scores[free], 4))
    hp["ensemble_w"] = dict(lstm=w[0], bayes=w[1], markov=w[2])
    hp["ensemble_val_mrr"] = round(scores[w], 4)
    hp["ensemble_min_markov"] = MIN_MARKOV
    print(f"[{city}] unconstrained {free} val MRR {scores[free]:.4f} | Markov >= {MIN_MARKOV}: {w} val MRR {scores[w]:.4f}",
          flush=True)

    # ---- test: reload the refitted LSTM, recompute the ensemble only
    st = Split(d, ["train", "val"], "test")
    bhm_t, mk_t = make(st)
    lstm_t = LSTMNextLoc(seed=SEED, markov=True, **LSTM_CFG)
    lstm_t.fit(st, epochs=0)                          # sets up the data arrays and Markov counts of the fit period
    saved = pickle.load(open(out / "lstm_test.pkl", "rb"))
    lstm_t.p = saved["p"]
    ranks, tops = [], []
    for bidx in st.batches(500):
        P = MarkovEnsemble(lstm_t, bhm_t, mk_t, w).predict(st, bidx)
        ranks.append(true_rank(P, st.y[bidx]))
        tops.append(np.argsort(-P, axis=1)[:, :20].astype(np.int32))
    ranks, tops = np.concatenate(ranks), np.concatenate(tops)

    # sanity: the reloaded LSTM must reproduce its saved test ranks
    R = pd.read_pickle(out / "test_ranks.pkl")
    chk = np.concatenate([true_rank(lstm_t.predict(st, b), st.y[b]) for b in st.batches(500)][:4])
    assert np.allclose(chk, R[f"rank::{NAMES['lstm']}"].to_numpy()[:len(chk)]), "reloaded LSTM differs"

    name = NAMES["ens"]
    met = pd.read_csv(out / "metrics.csv").set_index("model")
    m = metrics_from_ranks(ranks)
    row = {}
    for K in KS:
        prf = prf_at_k(tops, st.y, d.V, K)
        row.update({f"Accuracy@{K}": prf["accuracy"], f"Precision@{K}": prf["precision"], f"Recall@{K}": prf["recall"]})
    rc = roc_from_ranks(ranks, d.V)
    row.update(AUC=rc["auc"], MRR=m["MRR"], **{"Acc@1 (reference)": m["Acc@1"]})
    hp["ensemble_unconstrained_test"] = {k: round(float(met.loc[name, k]), 4) for k in row}
    for k, v in row.items():
        met.loc[name, k] = v
    met.reset_index().to_csv(out / "metrics.csv", index=False)
    roc = json.load(open(out / "roc.json"))
    roc["models"][name] = rc
    json.dump(roc, open(out / "roc.json", "w"))
    R[f"rank::{name}"] = ranks
    R.to_pickle(out / "test_ranks.pkl")
    z = dict(np.load(out / "test_top20.npz"))
    z[name] = tops
    np.savez_compressed(out / "test_top20.npz", **z)
    json.dump(hp, open(out / "hyperparameters.json", "w"), indent=2, default=float)
    print(f"[{city}] ensemble test " + " ".join(f"A@{K}={row[f'Accuracy@{K}']:.3f}" for K in KS) + f" AUC={rc['auc']:.4f}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    main(ap.parse_args().city)
