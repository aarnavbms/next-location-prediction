"""
Two-stage "candidate generation + learning to rank" model.

Stage 1  candidates: the K venues with the best reciprocal rank in any of four generators
         (Bayesian hierarchical Markov, LSTM, user frequency, distance x popularity).
Stage 2  a gradient-boosted tree classifier (scikit-learn HistGradientBoosting, the LightGBM algorithm)
         scores each (instance, candidate) pair from ~40 features; candidates are re-ranked by score.

Stacking without leakage: generators are fit on TRAIN and the ranker on VALIDATION instances; for TEST the
generators are refit on TRAIN+VAL and the frozen ranker scores the test instances.
Everything is vectorised as (n x K) arrays.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .common import Model, normalize_rows
from .stats import get_stats, pop_hour_rows, transition_rows, second_order_rows

FEATURE_GROUPS = {
    "bayes_markov": ["p_bhm", "r_bhm", "p_nb", "r_nb", "p_m1", "p_m2"],
    "lstm": ["p_lstm", "r_lstm", "p_lstm_anon", "lstm_x_bhm", "max_p_lstm"],
    "user": ["u_cnt", "u_share", "u_dec7", "u_dec60", "u_tr", "u_tr_share", "u_last_days", "u_hour_cnt",
             "u_cat_share", "dist_center", "log_hist_n", "cold"],
    "venue_context": ["log_pop", "p_pophour", "log_n_users", "cand_cat", "dist_km", "log_dist", "cat_trans",
                      "cat_hour", "is_prev", "is_prev2", "same_cat_prev", "hour", "weekend", "gap_h", "step",
                      "max_p_bhm"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def ranks_of(P):
    order = np.argsort(-P, axis=1, kind="stable")
    R = np.empty(P.shape, np.float32)
    np.put_along_axis(R, order, np.arange(1, P.shape[1] + 1, dtype=np.float32)[None, :].repeat(len(P), 0), 1)
    return R


class GBDTRanker(Model):
    name = "GBDT re-ranker (stacked)"

    def __init__(self, gens, K=60, params=None, features=None):
        """gens: fitted models {'bhm','lstm','nb','user','dist','m1','m2'}."""
        self.gens, self.K = gens, K
        self.features = features or FEATURES
        self.params = params or dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=50,
                                     l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                     n_iter_no_change=40, random_state=0)
        self.clf = None

    def features_for(self, split, idx):
        d, s, g = split.data, get_stats(split), self.gens
        ei = split.eval_inst
        n = len(idx)
        P = {k: g[k].predict(split, idx) for k in ("bhm", "lstm", "nb", "user", "dist")}
        P_anon = g["lstm"].predict(split, idx, unknown_user=True)
        R = {k: ranks_of(P[k]) for k in ("bhm", "lstm", "nb", "user", "dist")}
        score = np.maximum.reduce([1 / R["bhm"], 1 / R["lstm"], 0.9 / R["user"], 0.5 / R["dist"]])
        cand = np.argpartition(-score, self.K, axis=1)[:, :self.K]
        take = lambda A: np.take_along_axis(A, cand, 1)
        prev = split.e_prev[idx]
        prev2 = ei["prev2_v"].to_numpy()[idx]
        prev_c = ei["prev_c"].to_numpy()[idx]
        hour = ei["hour"].to_numpy()[idx]
        G, tot, _ = transition_rows(s, prev)
        R2, tot2 = second_order_rows(s, prev2, prev, d.V)
        M2 = (R2 + G) / (tot2[:, None] + 1.0)
        m = split.profile(idx, None, "visits")
        msum = np.maximum(m.sum(1, keepdims=True), 1)
        m7 = split.profile(idx, 7, "visits")
        m60 = split.profile(idx, 60, "visits")
        tr = split.profile(idx, None, "trans")
        last = split.profile(idx, None, "last")
        hv = split.profile(idx, None, "hourvis")
        ucat = (m @ d.cat_onehot_dense) / msum                         # user's share of visits per category
        clat = (m @ d.v_lat) / msum[:, 0]
        clon = (m @ d.v_lon) / msum[:, 0]
        cc = d.v_cat[cand]
        dist = d.dist_from(prev)
        from .common import haversine_km
        f = {
            "p_bhm": take(P["bhm"]), "r_bhm": take(R["bhm"]), "p_nb": take(P["nb"]), "r_nb": take(R["nb"]),
            "p_m1": take(G), "p_m2": take(M2),
            "p_lstm": take(P["lstm"]), "r_lstm": take(R["lstm"]), "p_lstm_anon": take(P_anon),
            "u_cnt": take(m), "u_share": take(m / msum), "u_dec7": take(m7 / np.maximum(m7.sum(1, keepdims=True), 1e-6)),
            "u_dec60": take(m60 / np.maximum(m60.sum(1, keepdims=True), 1e-6)), "u_tr": take(tr),
            "u_tr_share": take(tr / np.maximum(tr.sum(1, keepdims=True), 1)),
            "u_last_days": np.minimum(take(last), 999.0), "u_hour_cnt": take(hv),
            "u_cat_share": np.take_along_axis(ucat, cc, 1),
            "dist_center": np.where(m.sum(1)[:, None] > 0,
                                    haversine_km(clat[:, None], clon[:, None], d.v_lat[cand], d.v_lon[cand]), 99.0),
            "log_pop": np.log(s["pop"][cand]), "p_pophour": take(pop_hour_rows(s, split, idx)),
            "log_n_users": np.log1p(s["n_users"][cand]), "cand_cat": np.minimum(cc, 254),
            "dist_km": take(dist), "cat_trans": s["cat_trans"][prev_c[:, None], cc],
            "cat_hour": s["cat_hour"][hour[:, None], cc],
            "is_prev": (cand == prev[:, None]), "is_prev2": (cand == prev2[:, None]),
            "same_cat_prev": (cc == prev_c[:, None]),
        }
        f["log_dist"] = np.log(f["dist_km"] + 0.01)
        f["lstm_x_bhm"] = np.sqrt(f["p_lstm"] * f["p_bhm"])
        rep = lambda x: np.repeat(np.asarray(x, np.float32)[:, None], self.K, 1)
        f.update(hour=rep(hour), weekend=rep(ei["weekend"].to_numpy()[idx]), gap_h=rep(ei["gap_h"].to_numpy()[idx]),
                 step=rep(ei["step"].to_numpy()[idx]), log_hist_n=rep(np.log1p(split.hist_n[idx])),
                 cold=rep(split.cold[idx]), max_p_bhm=rep(P["bhm"].max(1)), max_p_lstm=rep(P["lstm"].max(1)))
        X = np.stack([np.asarray(f[k], np.float32) for k in FEATURES], axis=2)      # n x K x F
        label = (cand == split.y[idx][:, None])
        return X, cand, label, P["bhm"]

    # ------------------------------------------------------------------ train
    def build(self, split, idx_all, batch=1000):
        Xs, Ls, recall = [], [], []
        for i in range(0, len(idx_all), batch):
            idx = idx_all[i:i + batch]
            X, cand, label, _ = self.features_for(split, idx)
            Xs.append(X.reshape(-1, X.shape[2])); Ls.append(label.ravel()); recall.append(label.any(1))
        self.recall = float(np.concatenate(recall).mean())
        return np.concatenate(Xs), np.concatenate(Ls).astype(np.int8)

    def train(self, X, y):
        cols = [FEATURES.index(f) for f in self.features]
        cat = [f == "cand_cat" for f in self.features]
        self.clf = HistGradientBoostingClassifier(categorical_features=cat, **self.params)
        self.clf.fit(X[:, cols], y)
        self._cols = cols
        return self

    # ------------------------------------------------------------------ predict
    def scores_to_dist(self, X, cand, base):
        n, K, F = X.shape
        p = self.clf.predict_proba(X.reshape(-1, F)[:, self._cols])[:, 1].reshape(n, K)
        Q = np.zeros_like(base)
        np.put_along_axis(Q, cand, p, 1)
        return normalize_rows(0.98 * normalize_rows(Q) + 0.02 * base)

    def predict(self, split, idx):
        X, cand, _, base = self.features_for(split, np.asarray(idx))
        return self.scores_to_dist(X, cand, base)


class MarkovEnsemble(Model):
    """Three-way log-linear ensemble: p ∝ p_lstm^a · p_bayes^b · p_markov^c with a + b + c = 1, tuned on validation.
    Every member carries Markov transitions: the Bayesian model is a hierarchical Markov chain, the LSTM has a
    Markov copy feature, and the third member is the first-order Markov chain itself (user + crowd)."""
    name = "Ensemble (LSTM + Bayesian + Markov)"

    def __init__(self, lstm, bhm, markov, w=(0.4, 0.4, 0.2)):
        self.lstm, self.bhm, self.markov, self.w = lstm, bhm, markov, w

    def logs(self, split, idx):
        return [np.log(m.predict(split, idx) + 1e-9) for m in (self.lstm, self.bhm, self.markov)]

    @staticmethod
    def combine(logs, w):
        L = w[0] * logs[0] + w[1] * logs[1] + w[2] * logs[2]
        L -= L.max(1, keepdims=True)
        return normalize_rows(np.exp(L))

    def predict(self, split, idx, w=None):
        return self.combine(self.logs(split, idx), self.w if w is None else w)


class LogLinearEnsemble(Model):
    """p ∝ p_lstm^w · p_bhm^(1-w); w tuned on validation."""
    name = "Ensemble (LSTM × Bayesian)"

    def __init__(self, lstm, bhm, w=0.5):
        self.lstm, self.bhm, self.w = lstm, bhm, w

    def predict(self, split, idx, w=None):
        w = self.w if w is None else w
        L = w * np.log(self.lstm.predict(split, idx) + 1e-9) + (1 - w) * np.log(self.bhm.predict(split, idx) + 1e-9)
        L -= L.max(1, keepdims=True)
        return normalize_rows(np.exp(L))
