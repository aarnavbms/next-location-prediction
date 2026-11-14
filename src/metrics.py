"""Ranking metrics for next-location prediction."""
import numpy as np


def true_rank(P, y):
    """1-based rank of the true item; ties count half (no credit for constant scores)."""
    ts = P[np.arange(len(y)), y][:, None]
    return (P > ts).sum(1) + 1 + ((P == ts).sum(1) - 1) / 2.0


def metrics_from_ranks(r, ks=(1, 5, 10, 20), mrr_k=20, ndcg_k=10):
    r = np.asarray(r, float)
    out = {f"Acc@{k}": float(np.mean(r <= k)) for k in ks}
    out["MRR"] = float(np.mean(np.where(r <= mrr_k, 1.0 / r, 0.0)))
    out[f"NDCG@{ndcg_k}"] = float(np.mean(np.where(r <= ndcg_k, 1.0 / np.log2(r + 1), 0.0)))
    return out


def mrr(P, y):
    return metrics_from_ranks(true_rank(P, y))["MRR"]
