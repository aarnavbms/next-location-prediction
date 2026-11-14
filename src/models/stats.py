"""Sufficient statistics of the fit period, shared by the count-based models.
Each one is a single groupBy/count in Spark (see spark/spark_pipeline.py)."""
import numpy as np
import scipy.sparse as sp

N_HBIN = 8   # 3-hour bins


def hbin(hour):
    return (np.asarray(hour) // 3).astype(int)


def get_stats(split):
    if getattr(split, "_stats", None) is not None:
        return split._stats
    d = split.data
    V, C = d.V, d.C
    ck, fi = split.fit_ck, split.fit_inst
    s = {}
    pop = np.bincount(ck["v"], minlength=V).astype(np.float64) + 0.1
    s["pop"] = (pop / pop.sum()).astype(np.float32)
    ph = np.zeros((N_HBIN * 2, V))
    np.add.at(ph, (hbin(ck["hour"]) * 2 + ck["weekend"].to_numpy(), ck["v"].to_numpy()), 1.0)
    ph = ph + 20.0 * s["pop"][None, :]
    s["pop_hour"] = (ph / ph.sum(1, keepdims=True)).astype(np.float32)   # rows: hour-bin x weekend
    T = sp.csr_matrix((np.ones(len(fi), np.float32), (fi["prev_v"], fi["target_v"])), shape=(V, V))
    T.sum_duplicates()
    s["T"] = T
    s["T_row"] = np.asarray(T.sum(1)).ravel().astype(np.float32)
    f2 = fi[fi["prev2_v"] >= 0]
    key = f2["prev2_v"].to_numpy().astype(np.int64) * V + f2["prev_v"].to_numpy()
    uk, inv = np.unique(key, return_inverse=True)
    T2 = sp.csr_matrix((np.ones(len(f2), np.float32), (inv, f2["target_v"])), shape=(len(uk), V))
    T2.sum_duplicates()
    s["T2"], s["T2_keys"] = T2, uk
    ct = np.ones((C, C))
    np.add.at(ct, (fi["prev_c"].to_numpy(), fi["target_c"].to_numpy()), 1.0)
    s["cat_trans"] = (ct / ct.sum(1, keepdims=True)).astype(np.float32)
    chh = np.ones((24, C))
    np.add.at(chh, (fi["hour"].to_numpy(), fi["target_c"].to_numpy()), 1.0)
    s["cat_hour"] = (chh / chh.sum(1, keepdims=True)).astype(np.float32)
    s["n_target"] = np.bincount(fi["target_v"], minlength=V).astype(np.float64)
    s["n_users"] = np.bincount(ck.drop_duplicates(["u", "v"])["v"], minlength=V).astype(np.float32)
    split._stats = s
    return s


def pop_hour_rows(s, split, idx):
    ei = split.eval_inst
    return s["pop_hour"][hbin(ei["hour"].to_numpy()[idx]) * 2 + ei["weekend"].to_numpy()[idx]]


def transition_rows(s, prev):
    """Dense P_MLE(v | prev) rows and their totals (zeros where prev unseen)."""
    rows = s["T"][prev].toarray()
    tot = s["T_row"][prev]
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(tot[:, None] > 0, rows / np.maximum(tot[:, None], 1e-9), 0.0)
    return P.astype(np.float32), tot, rows


def second_order_rows(s, prev2, prev, V):
    key = np.asarray(prev2, np.int64) * V + np.asarray(prev)
    pos = np.clip(np.searchsorted(s["T2_keys"], key), 0, max(len(s["T2_keys"]) - 1, 0))
    found = (s["T2_keys"][pos] == key) & (np.asarray(prev2) >= 0) if len(s["T2_keys"]) else np.zeros(len(key), bool)
    rows = np.zeros((len(key), V), np.float32)
    if found.any():
        rows[found] = s["T2"][pos[found]].toarray()
    return rows, rows.sum(1)
