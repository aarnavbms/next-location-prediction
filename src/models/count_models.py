"""
Count-based models: baselines, Markov chains and Bayesian models.
All of them are built from the fit-period sufficient statistics (models/stats.py) plus the user's online history.
"""
import itertools

import numpy as np

from .common import Model, normalize_rows
from .stats import get_stats, pop_hour_rows, transition_rows, second_order_rows


# ----------------------------------------------------------------------------- baselines
class MostPopular(Model):
    name = "Most popular"

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        return np.tile(self.s["pop"], (len(idx), 1))


class PopularByTime(Model):
    name = "Popular at this time"

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        return pop_hour_rows(self.s, split, idx).copy()


class UserFrequency(Model):
    """The user's own (time-decayed) visit counts, backed off to popularity."""
    name = "User frequency"

    def __init__(self, k=0.1, tau_days=None):
        self.k, self.tau = k, tau_days

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        m = split.profile(idx, self.tau, "visits")
        return normalize_rows(m + self.k * self.s["pop"][None, :] * np.maximum(m.sum(1, keepdims=True), 1))


class DistancePopularity(Model):
    """Gravity model: popularity x exp(-distance / h) from the current venue."""
    name = "Distance x popularity"

    def __init__(self, h_km=1.0):
        self.h = h_km

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        prev = split.e_prev[idx]
        P = self.s["pop"][None, :] * np.exp(-split.data.dist_from(prev) / self.h)
        P[np.arange(len(idx)), prev] *= 0.05
        return normalize_rows(P)


# ----------------------------------------------------------------------------- Markov
class Markov1(Model):
    """First-order Markov chain; optional mix with the user's own transitions."""

    def __init__(self, lam_user=0.0, eps=1e-3):
        self.lam, self.eps = lam_user, eps
        self.name = "Markov-1 (global)" if lam_user == 0 else "Markov-1 (user + global)"

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        G, tot, _ = transition_rows(self.s, split.e_prev[idx])
        G = np.where(tot[:, None] > 0, G, self.s["pop"][None, :])
        if self.lam > 0:
            Ut = split.profile(idx, None, "trans")
            un = Ut.sum(1, keepdims=True)
            G = np.where(un > 0, self.lam * Ut / np.maximum(un, 1) + (1 - self.lam) * G, G)
        return normalize_rows(G + self.eps * self.s["pop"][None, :])


class Markov2(Model):
    """Second-order Markov chain interpolated with first order."""
    name = "Markov-2 (back-off)"

    def __init__(self, kappa=5.0, eps=1e-3):
        self.kappa, self.eps = kappa, eps

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx):
        ei = split.eval_inst
        prev, prev2 = split.e_prev[idx], ei["prev2_v"].to_numpy()[idx]
        G, tot, _ = transition_rows(self.s, prev)
        G = np.where(tot[:, None] > 0, G, self.s["pop"][None, :])
        R2, tot2 = second_order_rows(self.s, prev2, prev, split.data.V)
        P = (R2 + self.kappa * G) / (tot2[:, None] + self.kappa)
        return normalize_rows(P + self.eps * self.s["pop"][None, :])


# ----------------------------------------------------------------------------- Bayesian
class BayesianHierarchicalMarkov(Model):
    """
    Three nested Dirichlet-multinomial levels (each posterior mean is the next level's prior):
        B(v | hour, weekend)                                    smoothed popularity at this time
        G(v | prev)     = (n(prev,v)   + beta  B) / (N(prev)   + beta)        crowd transitions
        Q(v | u, prev)  = (m_u(v)      + gamma G) / (M_u       + gamma)       user's venue profile
        P(v | u, prev)  = (n_u(prev,v) + alpha Q) / (N_u(prev) + alpha)       user's own transitions
    m_u and n_u are time-decayed counts (half-life-style decay tau) and a power-law distance prior
    (d + 0.1 km)^-w can be multiplied in. alpha, beta, gamma, tau, w are tuned on validation (empirical Bayes).
    """
    name = "Bayesian hierarchical Markov"

    def __init__(self, alpha=3.0, beta=5.0, gamma=10.0, tau=None, w=0.0):
        self.alpha, self.beta, self.gamma, self.tau, self.w = alpha, beta, gamma, tau, w

    def fit(self, split):
        self.s = get_stats(split)
        return self

    def predict(self, split, idx, alpha=None, beta=None, gamma=None, tau="keep", w=None):
        a = self.alpha if alpha is None else alpha
        b = self.beta if beta is None else beta
        g = self.gamma if gamma is None else gamma
        tau = self.tau if tau == "keep" else tau
        w = self.w if w is None else w
        prev = split.e_prev[idx]
        base = pop_hour_rows(self.s, split, idx)
        _, tot, rows = transition_rows(self.s, prev)
        G = (rows + b * base) / (tot[:, None] + b)
        m = split.profile(idx, tau, "visits")
        Q = (m + g * G) / (m.sum(1, keepdims=True) + g)
        nu = split.profile(idx, tau, "trans")
        P = (nu + a * Q) / (nu.sum(1, keepdims=True) + a)
        if w > 0:
            P = P * (split.data.dist_from(prev) + 0.1) ** (-w)
        return normalize_rows(P)

    def tune(self, split, metric_fn, grid, n=3000, seed=0):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(split.eval_inst), min(n, len(split.eval_inst)), replace=False))
        y = split.y[idx]
        best, log = (-1.0, None), []
        for a, b, g, tau, w in itertools.product(grid["alpha"], grid["beta"], grid["gamma"], grid["tau"], grid["w"]):
            sc = metric_fn(self.predict(split, idx, a, b, g, tau, w), y)
            log.append(dict(alpha=a, beta=b, gamma=g, tau=tau, w=w, mrr=sc))
            if sc > best[0]:
                best = (sc, (a, b, g, tau, w))
        self.alpha, self.beta, self.gamma, self.tau, self.w = best[1]
        return best, log


class NaiveBayes(Model):
    """P(v | x) ∝ P(v) P(prev | v) P(hour | v) P(weekday | v) P(user | v), Laplace smoothing a."""
    name = "Naive Bayes (context)"

    def __init__(self, a=0.1):
        self.a = a

    def fit(self, split):
        d = split.data
        self.s = get_stats(split)
        fi = split.fit_inst
        V = d.V
        self.n_v = (self.s["n_target"] + 1.0).astype(np.float32)
        self.log_prior = np.log(self.n_v / self.n_v.sum()).astype(np.float32)
        self.C_hour = np.zeros((24, V), np.float32); np.add.at(self.C_hour, (fi["hour"], fi["target_v"]), 1)
        self.C_dow = np.zeros((7, V), np.float32); np.add.at(self.C_dow, (fi["dow"], fi["target_v"]), 1)
        self.U = d.U
        return self

    def predict(self, split, idx, a=None):
        a = self.a if a is None else a
        ei = split.eval_inst
        V = len(self.n_v)
        nv = self.n_v[None, :]
        L = np.tile(self.log_prior, (len(idx), 1))
        L += np.log((self.s["T"][split.e_prev[idx]].toarray() + a) / (nv + a * V))
        L += np.log((self.C_hour[ei["hour"].to_numpy()[idx]] + a) / (nv + a * 24))
        L += np.log((self.C_dow[ei["dow"].to_numpy()[idx]] + a) / (nv + a * 7))
        L += np.log((split.profile(idx, None, "visits") + a) / (nv + a * self.U))
        L -= L.max(1, keepdims=True)
        return normalize_rows(np.exp(L))
