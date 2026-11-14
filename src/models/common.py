"""
Shared data access for all models (one city at a time).

Leakage protocol
  * global statistics (transition counts, popularity, network weights) come only from the FIT splits;
  * user evidence is ONLINE: for an eval instance at time t, a model may use every check-in of that user
    strictly before t (fit period + earlier eval-period check-ins) - exactly what a deployed service knows.

User profiles are built lazily per batch with vectorised numpy (no V x V or per-instance Python loops), so
the same code handles the 7.9k-venue / 446k-check-in Tokyo data on a 2-core laptop.
"""
import numpy as np
import pandas as pd

from config import DATA_PROC

DAY = 86400.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, np.float64)) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return (12742.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).astype(np.float32)


class Data:
    def __init__(self, city):
        d = DATA_PROC / city
        self.city = city
        ck = pd.read_pickle(d / "checkins.pkl").sort_values(["u", "t"], kind="mergesort").reset_index(drop=True)
        self.checkins = ck
        self.inst = pd.read_pickle(d / "instances.pkl")
        self.venues = pd.read_csv(d / "venues.csv", keep_default_na=False)
        self.users = pd.read_csv(d / "users.csv")
        self.cats = pd.read_csv(d / "categories.csv")
        self.V, self.C, self.U = len(self.venues), len(self.cats), len(self.users)
        self.v_cat = self.venues["c"].to_numpy()
        self.v_lat = self.venues["lat"].to_numpy(np.float32)
        self.v_lon = self.venues["lon"].to_numpy(np.float32)
        self.cat_onehot_dense = np.zeros((self.V, self.C), np.float32)
        self.cat_onehot_dense[np.arange(self.V), self.v_cat] = 1.0
        # flat check-in arrays in (user, time) order
        self.ck_u = ck["u"].to_numpy()
        self.ck_v = ck["v"].to_numpy()
        self.ck_t = ck["t"].to_numpy()
        self.ck_hour = ck["hour"].to_numpy()
        self.ck_sess = ck["session"].to_numpy()
        self.ck_split = ck["split"].to_numpy()
        self.u_start = np.searchsorted(self.ck_u, np.arange(self.U))
        self.u_end = np.searchsorted(self.ck_u, np.arange(self.U), side="right")
        # next check-in is in the same trajectory?
        self.ck_cont = np.r_[(self.ck_sess[1:] == self.ck_sess[:-1]), False]

    def dist_from(self, venue_idx):
        """(n x V) km from each given venue to every venue."""
        v = np.asarray(venue_idx)
        return haversine_km(self.v_lat[v][:, None], self.v_lon[v][:, None], self.v_lat[None, :], self.v_lon[None, :])


class Split:
    """(fit splits, eval split) pair. Eval instances may be sub-sampled for tuning."""

    def __init__(self, data: Data, fit_splits, eval_split, max_eval=None, seed=0):
        self.data = data
        self.fit_splits = tuple(fit_splits)
        self.eval_split = eval_split
        ck, inst = data.checkins, data.inst
        fit_mask = np.isin(data.ck_split, self.fit_splits)
        self.fit_ck = ck[fit_mask]
        self.fit_inst = inst[inst["split"].isin(self.fit_splits)].reset_index(drop=True)
        ev = inst[inst["split"] == eval_split]
        if max_eval is not None and len(ev) > max_eval:
            ev = ev.sample(max_eval, random_state=seed).sort_index()
        self.eval_inst = ev.reset_index(drop=True)
        ei = self.eval_inst
        self.e_u = ei["u"].to_numpy()
        self.e_k = data.u_start[self.e_u] + ei["pos"].to_numpy()        # flat index of the target check-in
        self.e_prev = ei["prev_v"].to_numpy()
        self.e_t = ei["t"].to_numpy()
        self.e_hour = ei["hour"].to_numpy()
        self.y = ei["target_v"].to_numpy()
        self.yc = ei["target_c"].to_numpy()
        n_fit = np.bincount(data.ck_u[fit_mask], minlength=data.U)
        self.cold = n_fit[self.e_u] == 0
        self.hist_n = (self.e_k - data.u_start[self.e_u]).astype(np.float32)
        self._cache = {}

    # ------------------------------------------------------------------ lazy user evidence
    def _hist(self, idx):
        """Concatenated history positions for a batch: rows (batch row id) and flat check-in indices."""
        d = self.data
        a = d.u_start[self.e_u[idx]]
        b = self.e_k[idx]
        lens = b - a
        rows = np.repeat(np.arange(len(idx)), lens)
        offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        pos = np.repeat(a, lens) + offs
        return rows, pos

    def profile(self, idx, tau_days=None, kind="visits"):
        """Dense (len(idx) x V) user evidence before each instance's time.
        kind='visits'  : (decayed) visit counts per venue
        kind='trans'   : (decayed) counts of venue v right after the instance's prev venue (same trajectory)
        kind='last'    : days since the user last visited v (inf if never)
        kind='hourvis' : visits to v in the same 3-hour bin as the target hour"""
        idx = np.asarray(idx)
        key = (kind, tau_days, idx.tobytes())
        if key in self._cache:
            return self._cache[key]
        d, V = self.data, self.data.V
        rows, pos = self._hist(idx)
        t_now = self.e_t[idx][rows]
        if kind == "visits":
            w = np.ones(len(pos), np.float32) if tau_days is None else \
                np.exp(-(t_now - d.ck_t[pos]) / (tau_days * DAY)).astype(np.float32)
            out = np.bincount(rows * V + d.ck_v[pos], weights=w, minlength=len(idx) * V).reshape(len(idx), V)
        elif kind == "trans":
            nxt = pos + 1
            ok = d.ck_cont[pos] & (nxt < self.e_k[idx][rows]) & (d.ck_v[pos] == self.e_prev[idx][rows])
            r, p = rows[ok], nxt[ok]
            w = np.ones(len(p), np.float32) if tau_days is None else \
                np.exp(-(self.e_t[idx][r] - d.ck_t[p]) / (tau_days * DAY)).astype(np.float32)
            out = np.bincount(r * V + d.ck_v[p], weights=w, minlength=len(idx) * V).reshape(len(idx), V)
        elif kind == "last":
            last = np.full(len(idx) * V, -1, np.int64)
            np.maximum.at(last, rows * V + d.ck_v[pos], d.ck_t[pos])
            last = last.reshape(len(idx), V)
            out = np.where(last < 0, np.inf, (self.e_t[idx][:, None] - last) / DAY)
        elif kind == "hourvis":
            ok = (d.ck_hour[pos] // 3) == (self.e_hour[idx][rows] // 3)
            out = np.bincount(rows[ok] * V + d.ck_v[pos[ok]], minlength=len(idx) * V).reshape(len(idx), V)
        else:
            raise ValueError(kind)
        out = out.astype(np.float32)
        if len(self._cache) > 12:
            self._cache.clear()
        self._cache[key] = out
        return out

    def batches(self, size=2000):
        n = len(self.eval_inst)
        for i in range(0, n, size):
            yield np.arange(i, min(i + size, n))


def normalize_rows(P):
    P = np.maximum(P, 0)
    s = P.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return (P / s).astype(np.float32)


class Model:
    name = "base"

    def fit(self, split):
        return self

    def predict(self, split, idx):
        """(len(idx) x V) row-normalised probabilities over the city's venues."""
        raise NotImplementedError
