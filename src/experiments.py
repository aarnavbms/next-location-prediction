"""
Train, tune and evaluate every model for one city.

  Stage 1  fit on TRAIN, tune on VALIDATION
           - grid-search the count models (empirical Bayes for the hierarchical model)
           - train the LSTM with early stopping on validation MRR
           - tune the LSTM x Bayesian ensemble weight
           - build stacked features on validation instances and train the GBDT re-ranker (+ ablations)
  Stage 2  refit every generator on TRAIN+VAL, evaluate once on TEST

    python experiments.py --city NYC
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd

from config import RES_DIR, SEED
from metrics import true_rank, metrics_from_ranks, mrr
from models.common import Data, Split
from models.count_models import (MostPopular, PopularByTime, UserFrequency, DistancePopularity, Markov1, Markov2,
                                 BayesianHierarchicalMarkov, NaiveBayes)
from models.lstm_numpy import LSTMNextLoc
from models.ranker import GBDTRanker, LogLinearEnsemble, FEATURE_GROUPS, FEATURES

LSTM_CFG = dict(dropout=0.5, lr=2e-3, epochs=30)
BHM_GRID = dict(alpha=[3, 10, 30], beta=[5, 20, 60], gamma=[3, 10, 30], tau=[None, 60, 180], w=[0, 0.3])
RANK_TRAIN_MAX = 25000          # validation instances used to train the re-ranker


def tune_scalar(make, split, values, n=3000):
    idx = np.sort(np.random.default_rng(0).choice(len(split.eval_inst), min(n, len(split.eval_inst)), replace=False))
    sc = []
    for v in values:
        m = make(v).fit(split)
        sc.append(mrr(m.predict(split, idx), split.y[idx]))
    return values[int(np.argmax(sc))], {str(v): round(x, 5) for v, x in zip(values, sc)}


def ranks_for(model, split, batch=1000, top=0):
    d = split.data
    rv, rc, tops = [], [], []
    for idx in split.batches(batch):
        P = model.predict(split, idx)
        rv.append(true_rank(P, split.y[idx]))
        rc.append(true_rank(P @ d.cat_onehot_dense, split.yc[idx]))
        if top:
            tops.append(np.argsort(-P, axis=1)[:, :top].astype(np.int32))
    return np.concatenate(rv), np.concatenate(rc), (np.concatenate(tops) if top else None)


def main(city):
    T0 = time.time()
    out = RES_DIR / city
    out.mkdir(parents=True, exist_ok=True)
    d = Data(city)
    print(f"[{city}] {d.V} venues, {d.C} categories, {d.U} users, {len(d.inst):,} instances", flush=True)
    hp, tuning, timing = {}, {}, []

    # ============================================================ Stage 1
    sv = Split(d, ["train"], "val")
    hp["user_k"], tuning["user_k"] = tune_scalar(lambda k: UserFrequency(k, None), sv, [0.001, 0.01, 0.1, 0.5])
    hp["user_tau"], tuning["user_tau"] = tune_scalar(lambda t: UserFrequency(hp["user_k"], t), sv, [None, 14, 30, 90])
    hp["dist_h"], tuning["dist_h"] = tune_scalar(lambda h: DistancePopularity(h), sv, [0.3, 1, 3])
    hp["markov_lam"], tuning["markov_lam"] = tune_scalar(lambda l: Markov1(l), sv, [0.3, 0.5, 0.7, 0.9])
    hp["markov2_kappa"], tuning["markov2_kappa"] = tune_scalar(lambda k: Markov2(k), sv, [1, 5, 20])
    hp["nb_a"], tuning["nb_a"] = tune_scalar(lambda a: NaiveBayes(a), sv, [0.01, 0.05, 0.2, 1.0])
    t0 = time.time()
    bhm = BayesianHierarchicalMarkov().fit(sv)
    (best, (a, b, g, tau, w)), log = bhm.tune(sv, mrr, BHM_GRID)
    pd.DataFrame(log).to_csv(out / "tuning_bayesian_grid.csv", index=False)
    hp.update(bhm_alpha=a, bhm_beta=b, bhm_gamma=g, bhm_tau=tau, bhm_w=w)
    print(f"  Bayesian grid ({len(log)} configs, {time.time() - t0:.0f}s): {a, b, g, tau, w} MRR={best:.4f}", flush=True)
    print("  tuned:", hp, flush=True)

    def make_count_models():
        return {"Most popular": MostPopular(), "Popular at this time": PopularByTime(),
                "User frequency": UserFrequency(hp["user_k"], hp["user_tau"]),
                "Distance x popularity": DistancePopularity(hp["dist_h"]),
                "Markov-1 (global)": Markov1(0.0), "Markov-1 (user + global)": Markov1(hp["markov_lam"]),
                "Markov-2 (back-off)": Markov2(hp["markov2_kappa"]), "Naive Bayes (context)": NaiveBayes(hp["nb_a"]),
                "Bayesian hierarchical Markov": BayesianHierarchicalMarkov(a, b, g, tau, w)}

    mv = make_count_models()
    for m in mv.values():
        m.fit(sv)
    t0 = time.time()
    lstm_v = LSTMNextLoc(seed=SEED, **LSTM_CFG).fit(sv, val_split=sv, patience=4)
    hp["lstm_best_epoch"] = lstm_v.best_epoch
    timing.append(dict(stage="val", model="LSTM", seconds=round(time.time() - t0, 1)))
    pd.DataFrame(lstm_v.history).to_csv(out / "lstm_history_val.csv", index=False)
    mv["LSTM"] = lstm_v

    ens = LogLinearEnsemble(lstm_v, mv["Bayesian hierarchical Markov"])
    idx = np.sort(np.random.default_rng(1).choice(len(sv.eval_inst), min(3000, len(sv.eval_inst)), replace=False))
    ws = [0.2, 0.35, 0.5, 0.65, 0.8]
    sc = [mrr(ens.predict(sv, idx, w_), sv.y[idx]) for w_ in ws]
    hp["ensemble_w_lstm"] = ws[int(np.argmax(sc))]
    tuning["ensemble_w"] = dict(zip(map(str, ws), sc))

    gens = lambda m: dict(bhm=m["Bayesian hierarchical Markov"], lstm=m["LSTM"], nb=m["Naive Bayes (context)"],
                          user=m["User frequency"], dist=m["Distance x popularity"])
    ranker = GBDTRanker(gens(mv))
    ridx = np.sort(np.random.default_rng(2).choice(len(sv.eval_inst), min(RANK_TRAIN_MAX, len(sv.eval_inst)),
                                                   replace=False))
    t0 = time.time()
    Xv, yv = ranker.build(sv, ridx)
    t_feat = time.time() - t0
    t0 = time.time()
    ranker.train(Xv, yv)
    hp.update(ranker_rows=int(len(yv)), ranker_instances=int(len(ridx)), ranker_trees=int(ranker.clf.n_iter_),
              candidate_recall_val=round(ranker.recall, 4))
    timing.append(dict(stage="val", model="GBDT re-ranker", seconds=round(t_feat + time.time() - t0, 1)))
    print(f"  ranker: {len(yv):,} rows, recall@K {ranker.recall:.3f}, {ranker.clf.n_iter_} trees "
          f"({t_feat:.0f}s features, {time.time() - t0:.0f}s fit)", flush=True)
    ablations = {}
    for gname in FEATURE_GROUPS:
        feats = [f for f in FEATURES if f not in FEATURE_GROUPS[gname]]
        ablations[gname] = GBDTRanker(ranker.gens, features=feats).train(Xv, yv)
    # permutation importance on a sample
    from sklearn.inspection import permutation_importance
    samp = np.random.default_rng(3).choice(len(yv), min(60000, len(yv)), replace=False)
    pi = permutation_importance(ranker.clf, Xv[samp], yv[samp], scoring="neg_log_loss", n_repeats=3,
                                random_state=0, n_jobs=1)
    pd.DataFrame({"feature": FEATURES, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False).to_csv(out / "ranker_feature_importance.csv", index=False)
    del Xv, yv

    # validation scores (sample) for the report's over-fitting check
    sv_small = Split(d, ["train"], "val", max_eval=6000, seed=4)
    sv_small._stats = sv._stats
    rows = []
    for name, m in {**mv, ens.name: ens}.items():
        rows.append(dict(model=name, **metrics_from_ranks(ranks_for(m, sv_small)[0])))
    pd.DataFrame(rows).to_csv(out / "val_metrics.csv", index=False)

    # ============================================================ Stage 2
    print(f"[{city}] Stage 2: refit on TRAIN+VAL, evaluate on TEST", flush=True)
    st = Split(d, ["train", "val"], "test")
    mt = make_count_models()
    for m in mt.values():
        m.fit(st)
    t0 = time.time()
    lstm_t = LSTMNextLoc(seed=SEED, **LSTM_CFG).fit(st, epochs=hp["lstm_best_epoch"], sched_epochs=LSTM_CFG["epochs"])
    timing.append(dict(stage="test", model="LSTM", seconds=round(time.time() - t0, 1)))
    pd.DataFrame(lstm_t.history).to_csv(out / "lstm_history_test.csv", index=False)
    mt["LSTM"] = lstm_t
    ens_t = LogLinearEnsemble(lstm_t, mt["Bayesian hierarchical Markov"], hp["ensemble_w_lstm"])
    mt[ens_t.name] = ens_t
    ranker.gens = gens(mt)
    for a_ in ablations.values():
        a_.gens = ranker.gens

    res = st.eval_inst[["u", "prev_v", "prev2_v", "target_v", "target_c", "hour", "dow", "weekend", "gap_h", "t",
                        "step", "revisit", "new_venue", "cold_user"]].copy()
    res["hist_n"] = st.hist_n
    rows_v, rows_c, tops = [], [], {}
    for name, m in mt.items():
        t0 = time.time()
        rv, rc, top = ranks_for(m, st, top=10)
        res[f"rank::{name}"], res[f"crank::{name}"] = rv, rc
        tops[name] = top
        rows_v.append(dict(model=name, **metrics_from_ranks(rv), predict_s=round(time.time() - t0, 1)))
        rows_c.append(dict(model=name, **metrics_from_ranks(rc)))
        print(f"  {name:30s} Acc@1={rows_v[-1]['Acc@1']:.3f} Acc@5={rows_v[-1]['Acc@5']:.3f} "
              f"Acc@10={rows_v[-1]['Acc@10']:.3f} MRR={rows_v[-1]['MRR']:.3f} | cat Acc@1={rows_c[-1]['Acc@1']:.3f}",
              flush=True)
    # re-ranker + ablations share one pass of feature building
    t0 = time.time()
    rk = {"full": [], **{g_: [] for g_ in ablations}}
    rc_full, top_full = [], []
    for idx in st.batches(1000):
        X, cand, _, base = ranker.features_for(st, idx)
        for key, model in [("full", ranker), *ablations.items()]:
            P = model.scores_to_dist(X, cand, base)
            rk[key].append(true_rank(P, st.y[idx]))
            if key == "full":
                rc_full.append(true_rank(P @ d.cat_onehot_dense, st.yc[idx]))
                top_full.append(np.argsort(-P, axis=1)[:, :10].astype(np.int32))
    name = ranker.name
    res[f"rank::{name}"] = np.concatenate(rk["full"])
    res[f"crank::{name}"] = np.concatenate(rc_full)
    tops[name] = np.concatenate(top_full)
    rows_v.append(dict(model=name, **metrics_from_ranks(res[f"rank::{name}"]), predict_s=round(time.time() - t0, 1)))
    rows_c.append(dict(model=name, **metrics_from_ranks(res[f"crank::{name}"])))
    print(f"  {name:30s} Acc@1={rows_v[-1]['Acc@1']:.3f} Acc@5={rows_v[-1]['Acc@5']:.3f} "
          f"Acc@10={rows_v[-1]['Acc@10']:.3f} MRR={rows_v[-1]['MRR']:.3f}", flush=True)
    abl = [dict(variant="all features", **metrics_from_ranks(res[f"rank::{name}"]))]
    for g_ in ablations:
        abl.append(dict(variant=f"without {g_}", **metrics_from_ranks(np.concatenate(rk[g_]))))
    pd.DataFrame(abl).to_csv(out / "ranker_ablation.csv", index=False)

    pd.DataFrame(rows_v).to_csv(out / "test_metrics_venue.csv", index=False)
    pd.DataFrame(rows_c).to_csv(out / "test_metrics_category.csv", index=False)
    res.to_pickle(out / "test_ranks.pkl")
    np.savez_compressed(out / "test_top10.npz", **{k: v for k, v in tops.items()})
    pd.DataFrame(timing).to_csv(out / "timing.csv", index=False)
    # artefacts for the web demo
    with open(out / "lstm_test.pkl", "wb") as f:
        pickle.dump(dict(p=lstm_t.p, cfg=lstm_t.cfg, copy_tau=lstm_t.copy_tau), f)
    hp["runtime_min"] = round((time.time() - T0) / 60, 1)
    with open(out / "hyperparameters.json", "w") as f:
        json.dump(dict(hyperparameters=hp, tuning=tuning), f, indent=2, default=lambda x: None if x is None else float(x))
    print(f"[{city}] done in {hp['runtime_min']} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    main(ap.parse_args().city)
