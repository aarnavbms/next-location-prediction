"""
LSTM next-location model, written from scratch in NumPy (forward pass, BPTT, Adam, gradient clipping).
An equivalent PyTorch version for GPUs is in pytorch/lstm_torch.py.

    input   x_t = [E_venue(v_t) ; E_hour(hour_t) ; E_cat(cat_t)]
    LSTM    h_t = LSTM(x_t, h_{t-1})
    output  o_t = [h_t ; E_thour(target hour) ; E_wk(target weekend) ; E_gap(gap bucket) ; E_user(u)]
            p(v_{t+1}) = softmax(W o_t + b + sum_j c_j(o_t) · F_j(u, v)),   c_j(o_t) = a_j + w_j · o_t

The last term is a gated copy (pointer) mechanism over the user's own history, in the spirit of DeepMove /
LSTPM / pointer-generator networks. F = [log(1 + 30-day-decayed visits), log(1 + own transitions from the
current venue), log(1 + visits in the same 3-hour slot), recency exp(-days since last visit / 7)], all counted
strictly before the target. The gate c(o_t) depends on the context, so the network learns when a user returns
to known places and when they explore. ~80% of real next check-ins are revisits.

With markov=True a fifth copy feature is added: log(1 + crowd transitions prev -> v), the first-order Markov
chain counted on the fit period. The context gate then decides, per prediction, how much to trust the crowd's
Markov transitions from the current place next to the user's own history.

The user embedding has an extra "unknown user" row; 15% of training rows use it, so the same network
serves brand-new users (and the anonymous visitor of the web demo). Only targets inside a trajectory
(gap <= 24 h) contribute to the loss.
"""
import time

import numpy as np

from .common import Model, normalize_rows, DAY

GAP_EDGES_H = np.array([0.25, 0.5, 1, 2, 4, 8])   # 7 buckets


def sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class LSTMNextLoc(Model):
    name = "LSTM"

    def __init__(self, dv=64, dh=8, dc=16, H=128, dt=16, dw=4, dg=8, du=32, L=32, epochs=10, batch=64,
                 lr=3e-3, dropout=0.2, p_unknown=0.15, clip=5.0, wd=0.0, copy=True, copy_tau=30.0, seed=0,
                 verbose=True, markov=False):
        self.cfg = dict(dv=dv, dh=dh, dc=dc, H=H, dt=dt, dw=dw, dg=dg, du=du)
        self.L, self.epochs, self.batch, self.lr = L, epochs, batch, lr
        self.dropout, self.p_unknown, self.clip, self.seed, self.verbose = dropout, p_unknown, clip, seed, verbose
        self.wd = wd                       # decoupled (AdamW) weight decay on embeddings and weight matrices
        self.copy, self.copy_tau = copy, copy_tau
        self.markov = markov
        self.NJ = 5 if markov else 4
        if markov:
            self.name = "LSTM + Markov"
        self.best_epoch = None
        self.history = []
        self.p = None

    # ------------------------------------------------------------------ parameters
    def _init(self, V, C, U):
        r = np.random.default_rng(self.seed)
        c = self.cfg
        D, H = c["dv"] + c["dh"] + c["dc"], c["H"]
        O = H + c["dt"] + c["dw"] + c["dg"] + c["du"]
        f = np.float32
        p = {"Ev": r.normal(0, 0.1, (V + 1, c["dv"])).astype(f), "Eh": r.normal(0, 0.1, (24, c["dh"])).astype(f),
             "Ec": r.normal(0, 0.1, (C + 1, c["dc"])).astype(f),
             "W": (r.normal(0, 1, (D + H, 4 * H)) / np.sqrt(D + H)).astype(f), "b": np.zeros(4 * H, f),
             "Et": r.normal(0, 0.1, (24, c["dt"])).astype(f), "Ew": r.normal(0, 0.1, (2, c["dw"])).astype(f),
             "Eg": r.normal(0, 0.1, (len(GAP_EDGES_H) + 1, c["dg"])).astype(f),
             "Eu": r.normal(0, 0.1, (U + 1, c["du"])).astype(f),
             "Wo": (r.normal(0, 1, (O, V)) / np.sqrt(O)).astype(f), "bo": np.zeros(V, f),
             "cp": np.array([1.0, 1.0, 0.5, 0.5, 0.5][:self.NJ], f), "Wg": np.zeros((O, self.NJ), f)}
        p["b"][H:2 * H] = 1.0
        self.p = p
        self._reset_opt()

    def _reset_opt(self):
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.vv = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.step = 0

    # ------------------------------------------------------------------ forward / backward
    def _forward(self, xv, xh, xc, valid, ct, cw, cg, cu, train):
        p, H = self.p, self.cfg["H"]
        B, T = xv.shape
        X = np.concatenate([p["Ev"][xv], p["Eh"][xh], p["Ec"][xc]], axis=2)
        h = np.zeros((B, H), np.float32)
        c = np.zeros((B, H), np.float32)
        hs, cs, gates, zs = [], [], [], []
        for t in range(T):
            z = np.concatenate([X[:, t], h], axis=1)
            a = z @ p["W"] + p["b"]
            i, f, o = sigmoid(a[:, :H]), sigmoid(a[:, H:2 * H]), sigmoid(a[:, 2 * H:3 * H])
            g = np.tanh(a[:, 3 * H:])
            c_new = f * c + i * g
            h_new = o * np.tanh(c_new)
            m = valid[:, t:t + 1]
            c = np.where(m, c_new, c)
            h = np.where(m, h_new, h)
            zs.append(z); gates.append((i, f, o, g)); cs.append(c)
            hs.append(h)
        O = np.concatenate([np.stack(hs, 1), p["Et"][ct], p["Ew"][cw], p["Eg"][cg], p["Eu"][cu]], axis=2)
        drop = None
        if train and self.dropout > 0:
            drop = (np.random.random(O.shape) > self.dropout).astype(np.float32) / (1 - self.dropout)
            O = O * drop
        cache = dict(X=X, zs=zs, gates=gates, cs=cs, valid=valid, drop=drop, xv=xv, xh=xh, xc=xc,
                     ct=ct, cw=cw, cg=cg, cu=cu)
        return O, cache

    def _backward(self, dO, cache):
        p, c = self.p, self.cfg
        H = c["H"]
        g = {k: np.zeros_like(v) for k, v in p.items() if k not in ("Wo", "bo", "cp", "Wg")}
        if cache["drop"] is not None:
            dO = dO * cache["drop"]
        dHs = dO[:, :, :H]
        o1 = H + c["dt"]; o2 = o1 + c["dw"]; o3 = o2 + c["dg"]
        np.add.at(g["Et"], cache["ct"].ravel(), dO[:, :, H:o1].reshape(-1, c["dt"]))
        np.add.at(g["Ew"], cache["cw"].ravel(), dO[:, :, o1:o2].reshape(-1, c["dw"]))
        np.add.at(g["Eg"], cache["cg"].ravel(), dO[:, :, o2:o3].reshape(-1, c["dg"]))
        np.add.at(g["Eu"], cache["cu"].ravel(), dO[:, :, o3:].reshape(-1, c["du"]))
        B, T, _ = dHs.shape
        D = cache["X"].shape[2]
        dX = np.zeros_like(cache["X"])
        dh_next = np.zeros((B, H), np.float32)
        dc_next = np.zeros((B, H), np.float32)
        for t in reversed(range(T)):
            m = cache["valid"][:, t:t + 1].astype(np.float32)
            i, f, o, gg = cache["gates"][t]
            c_t = cache["cs"][t]
            c_prev = cache["cs"][t - 1] if t > 0 else np.zeros_like(c_t)
            dh = dHs[:, t] + dh_next
            dh_eff = dh * m
            tc = np.tanh(c_t)
            do = dh_eff * tc
            dc = dc_next * m + dh_eff * o * (1 - tc * tc)
            di, df, dg = dc * gg, dc * c_prev, dc * i
            da = np.concatenate([di * i * (1 - i), df * f * (1 - f), do * o * (1 - o), dg * (1 - gg * gg)], axis=1)
            g["W"] += cache["zs"][t].T @ da
            g["b"] += da.sum(0)
            dz = da @ p["W"].T
            dX[:, t] = dz[:, :D]
            dh_next = dz[:, D:] + dh * (1 - m)
            dc_next = dc * f * m + dc_next * (1 - m)
        dv, dh_ = c["dv"], c["dh"]
        np.add.at(g["Ev"], cache["xv"].ravel(), dX[:, :, :dv].reshape(-1, dv))
        np.add.at(g["Eh"], cache["xh"].ravel(), dX[:, :, dv:dv + dh_].reshape(-1, dh_))
        np.add.at(g["Ec"], cache["xc"].ravel(), dX[:, :, dv + dh_:].reshape(-1, c["dc"]))
        return g

    def _adam(self, g, lr):
        tot = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        scale = np.float32(min(1.0, self.clip / (tot + 1e-8)))
        self.step += 1
        b1, b2 = 0.9, 0.999
        c1, c2 = 1 - b1 ** self.step, 1 - b2 ** self.step
        for k in self.p:
            gk = g[k] * scale
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.vv[k] = b2 * self.vv[k] + (1 - b2) * gk * gk
            self.p[k] -= (lr * (self.m[k] / c1) / (np.sqrt(self.vv[k] / c2) + 1e-8)).astype(np.float32)
            if self.wd and k not in ("b", "bo", "cp", "Wg"):
                self.p[k] *= np.float32(1 - lr * self.wd)

    # ------------------------------------------------------------------ data
    def _arrays(self, d):
        self.d = d
        ck = d.checkins
        self.A = dict(v=d.ck_v, c=ck["c"].to_numpy(), hour=d.ck_hour, wk=ck["weekend"].to_numpy(),
                      gapb=np.searchsorted(GAP_EDGES_H, ck["gap_h"].to_numpy()), u=d.ck_u,
                      cont=np.r_[False, d.ck_cont[:-1]])   # cont[k]: check-in k continues the trajectory of k-1

    def copy_feats(self, ks):
        """(n x NJ x V) history features over the user's check-ins strictly before each flat index k
        (+ the crowd Markov transitions from the previous venue when markov=True)."""
        d, V = self.d, self.d.V
        ks = np.asarray(ks)
        a = d.u_start[d.ck_u[ks]]
        lens = ks - a
        rows = np.repeat(np.arange(len(ks)), lens)
        pos = np.repeat(a, lens) + (np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens))
        w = np.exp(-(d.ck_t[ks][rows] - d.ck_t[pos]) / (self.copy_tau * DAY))
        vis = np.bincount(rows * V + d.ck_v[pos], weights=w, minlength=len(ks) * V).reshape(len(ks), V)
        ok = d.ck_cont[pos] & (pos + 1 < ks[rows]) & (d.ck_v[pos] == d.ck_v[ks - 1][rows])
        tr = np.bincount(rows[ok] * V + d.ck_v[pos[ok] + 1], minlength=len(ks) * V).reshape(len(ks), V)
        hb = (d.ck_hour[pos] // 3) == (d.ck_hour[ks][rows] // 3)
        hv = np.bincount(rows[hb] * V + d.ck_v[pos[hb]], minlength=len(ks) * V).reshape(len(ks), V)
        last = np.full(len(ks) * V, -1e18)
        np.maximum.at(last, rows * V + d.ck_v[pos], d.ck_t[pos].astype(np.float64))
        rec = np.exp(-(d.ck_t[ks][:, None] - last.reshape(len(ks), V)) / (7 * DAY))
        feats = [np.log1p(vis), np.log1p(tr), np.log1p(hv), rec]
        if self.markov:
            # other people's Markov transitions from the previous venue: crowd counts of the fit period minus the
            # user's own fit-period transitions. Without the subtraction the "crowd" feature would carry the user's
            # own later trips (and the training target itself) during training, which is not available at test time;
            # the user's own past transitions already enter through the second feature.
            M = self.T[d.ck_v[ks - 1]].toarray()
            key = d.ck_u[ks].astype(np.int64) * d.V + d.ck_v[ks - 1]
            pos = np.clip(np.searchsorted(self.UT_keys, key), 0, max(len(self.UT_keys) - 1, 0))
            hit = self.UT_keys[pos] == key if len(self.UT_keys) else np.zeros(len(ks), bool)
            if hit.any():
                M[hit] -= self.UT[pos[hit]].toarray()
            feats.append(np.log1p(np.maximum(M, 0)))
        return np.stack(feats, 1).astype(np.float32)

    def _chunks(self, d, fit_splits):
        L = self.L
        fit = np.isin(d.ck_split, fit_splits)
        n_fit = np.bincount(d.ck_u[fit], minlength=d.U)
        st, en, lf = [], [], []
        for u in range(d.U):
            a, n = d.u_start[u], int(n_fit[u])       # chronological split -> fit part is a prefix
            s = 0
            while n >= 2 and s < n - 1:
                st.append(a + s); en.append(a + min(s + L + 1, n)); lf.append(0 if s == 0 else L // 2)
                if s + L + 1 >= n:
                    break
                s += L // 2
        return np.array(st), np.array(en), np.array(lf)

    def _batch(self, st, en, lf, V, C, U, rng):
        L, A = self.L, self.A
        B = len(st)
        xv = np.full((B, L), V); xh = np.zeros((B, L), int); xc = np.full((B, L), C)
        yt = np.zeros((B, L), int); ct = np.zeros((B, L), int); cw = np.zeros((B, L), int)
        cg = np.zeros((B, L), int); cu = np.full((B, L), U)
        valid = np.zeros((B, L), bool); lm = np.zeros((B, L), np.float32)
        for b in range(B):
            s, n = st[b], en[b] - st[b] - 1
            sl, tl = slice(s, s + n), slice(s + 1, s + 1 + n)
            xv[b, :n], xh[b, :n], xc[b, :n] = A["v"][sl], A["hour"][sl], A["c"][sl]
            yt[b, :n], ct[b, :n], cw[b, :n], cg[b, :n] = A["v"][tl], A["hour"][tl], A["wk"][tl], A["gapb"][tl]
            cu[b, :n] = A["u"][s] if rng.random() > self.p_unknown else U
            valid[b, :n] = True
            lm[b, lf[b]:n] = A["cont"][tl][lf[b]:]
        return xv, xh, xc, valid, yt, ct, cw, cg, cu, lm

    # ------------------------------------------------------------------ API
    def fit(self, split, epochs=None, lr=None, warm=False, val_split=None, val_n=3000, patience=4, sched_epochs=None):
        """Train on split.fit_splits. With val_split: evaluate MRR on a fixed sample after each epoch,
        keep the best weights (early stopping) and record best_epoch."""
        d = split.data
        V, C, U = d.V, d.C, d.U
        self._arrays(d)
        if self.markov:
            from .stats import get_stats
            self.T = get_stats(split)["T"].tocsr()       # crowd transitions of the FIT period only
            import scipy.sparse as sp
            fi = split.fit_inst
            key = fi["u"].to_numpy().astype(np.int64) * V + fi["prev_v"].to_numpy()
            self.UT_keys, inv = np.unique(key, return_inverse=True)
            self.UT = sp.csr_matrix((np.ones(len(fi), np.float32), (inv, fi["target_v"].to_numpy())),
                                    shape=(len(self.UT_keys), V))
            self.UT.sum_duplicates()
        if not warm or self.p is None:
            self._init(V, C, U)
        else:
            self._reset_opt()
        epochs = self.epochs if epochs is None else epochs
        lr0 = self.lr if lr is None else lr
        st, en, lf = self._chunks(d, split.fit_splits)
        rng = np.random.default_rng(self.seed + (7 if warm else 0))
        nb = int(np.ceil(len(st) / self.batch))
        total = (sched_epochs or epochs) * nb        # cosine schedule length (kept fixed when refitting)
        best = (-1.0, None, 0)
        if val_split is not None:
            from metrics import mrr
            vidx = np.sort(np.random.default_rng(1).choice(len(val_split.eval_inst),
                                                           min(val_n, len(val_split.eval_inst)), replace=False))
        for ep in range(epochs):
            t0 = time.time()
            perm = rng.permutation(len(st))
            tl, tn = 0.0, 0.0
            for bi in range(nb):
                sel = perm[bi * self.batch:(bi + 1) * self.batch]
                xv, xh, xc, valid, yt, ct, cw, cg, cu, lm = self._batch(st[sel], en[sel], lf[sel], V, C, U, rng)
                O, cache = self._forward(xv, xh, xc, valid, ct, cw, cg, cu, train=True)
                B, T, Od = O.shape
                O2 = O.reshape(-1, Od)
                keep = lm.ravel() > 0                       # only rows with a loss (saves ~half the output layer)
                O2k, y = O2[keep], yt.ravel()[keep]
                logits = O2k @ self.p["Wo"] + self.p["bo"]
                if self.copy:
                    ks = (st[sel][:, None] + 1 + np.arange(T)[None, :]).ravel()[keep]
                    F = self.copy_feats(ks)                                         # n x NJ x V
                    cg_ = self.p["cp"][None, :] + O2k @ self.p["Wg"]               # n x NJ context gate
                    logits += np.einsum("nj,njv->nv", cg_, F)
                logits -= logits.max(1, keepdims=True)
                P = np.exp(logits); P /= P.sum(1, keepdims=True)
                n = max(len(y), 1)
                tl += float(-np.log(P[np.arange(len(y)), y] + 1e-12).sum()); tn += len(y)
                P[np.arange(len(y)), y] -= 1.0
                P /= n
                g_Wo = O2k.T @ P
                g_bo = P.sum(0)
                dO2 = np.zeros_like(O2)
                dO2[keep] = P @ self.p["Wo"].T
                if self.copy:
                    sg = np.einsum("nv,njv->nj", P, F)                              # dL/dgate
                    g_cp, g_Wg = sg.sum(0), O2k.T @ sg
                    dO2[keep] += sg @ self.p["Wg"].T
                g = self._backward(dO2.reshape(B, T, Od), cache)
                g["Wo"], g["bo"] = g_Wo, g_bo
                g["cp"] = g_cp if self.copy else np.zeros_like(self.p["cp"])
                g["Wg"] = g_Wg if self.copy else np.zeros_like(self.p["Wg"])
                lr = lr0 * 0.5 * (1 + np.cos(np.pi * min(self.step, total) / total))
                self._adam(g, max(lr, lr0 * 0.03))
            rec = dict(epoch=len(self.history) + 1, warm=warm, loss=tl / max(tn, 1), seconds=round(time.time() - t0, 1))
            if val_split is not None:
                self._arrays(d)
                rec["val_mrr"] = float(np.mean([mrr(self.predict(val_split, vidx[i:i + 1000]), val_split.y[vidx[i:i + 1000]])
                                                for i in range(0, len(vidx), 1000)]))
                if rec["val_mrr"] > best[0]:
                    best = (rec["val_mrr"], {k: v.copy() for k, v in self.p.items()}, ep + 1)
            self.history.append(rec)
            if self.verbose:
                print(f"    LSTM epoch {ep + 1}/{epochs} loss={rec['loss']:.4f}"
                      + (f" val_mrr={rec['val_mrr']:.4f}" if 'val_mrr' in rec else "")
                      + f" ({time.time() - t0:.0f}s, {len(st)} chunks)", flush=True)
            if val_split is not None and ep + 1 - best[2] >= patience:
                break
        if val_split is not None and best[1] is not None:
            self.p, self.best_epoch = best[1], best[2]
        return self

    def context(self, split, idx, unknown_user=False):
        """Last-L history windows ending right before each eval target."""
        A, L, d = self.A, self.L, split.data
        V, C, U = d.V, d.C, d.U
        k = split.e_k[idx]
        B = len(idx)
        xv = np.full((B, L), V); xh = np.zeros((B, L), int); xc = np.full((B, L), C)
        valid = np.zeros((B, L), bool)
        for b in range(B):
            a = max(d.u_start[split.e_u[idx[b]]], k[b] - L)
            n = k[b] - a
            xv[b, L - n:], xh[b, L - n:], xc[b, L - n:] = A["v"][a:k[b]], A["hour"][a:k[b]], A["c"][a:k[b]]
            valid[b, L - n:] = True
        rep = lambda x: np.repeat(np.asarray(x)[:, None], L, 1)
        cu = np.full(B, U) if unknown_user else split.e_u[idx].copy()
        cu[split.cold[idx]] = U                       # users never seen in training -> unknown embedding
        return xv, xh, xc, valid, rep(A["hour"][k]), rep(A["wk"][k]), rep(A["gapb"][k]), rep(cu)

    def predict(self, split, idx, unknown_user=False):
        O, _ = self._forward(*self.context(split, idx, unknown_user), train=False)
        logits = O[:, -1] @ self.p["Wo"] + self.p["bo"]
        if self.copy:
            F = self.copy_feats(split.e_k[idx])
            logits += np.einsum("nj,njv->nv", self.p["cp"][None, :] + O[:, -1] @ self.p["Wg"], F)
        logits -= logits.max(1, keepdims=True)
        return normalize_rows(np.exp(logits))
