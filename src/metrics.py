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


# ------------------------------------------------------------------ classification view of the ranking
def prf_at_k(top, y, V, k):
    """Accuracy, macro precision and macro recall when the model "predicts" the K venues it ranks highest.

    accuracy  : share of test check-ins whose true venue is in the top K (micro, = hit rate)
    recall    : per venue, share of its test occurrences that the model had in its top K; averaged over the
                venues that occur as a true next stop (macro, so rare places count as much as busy ones)
    precision : per venue, of the times the model put it in a top K, the share where it really was the next
                stop; averaged over the venues the model predicted at least once (macro)
    """
    top = np.asarray(top)[:, :k]
    y = np.asarray(y)
    hit = (top == y[:, None]).any(1)
    n_true = np.bincount(y, minlength=V)
    n_hit = np.bincount(y[hit], minlength=V)
    n_pred = np.bincount(top.ravel(), minlength=V)
    rec = n_hit[n_true > 0] / n_true[n_true > 0]
    prec = n_hit[n_pred > 0] / n_pred[n_pred > 0]
    return dict(accuracy=float(hit.mean()), precision=float(prec.mean()), recall=float(rec.mean()))


def roc_from_ranks(r, V, n_points=400):
    """ROC of the rule "predict a venue if it is in the top k", swept over k = 1..V.

    Each test check-in has one positive (the true venue) and V-1 negatives. At cut-off k:
        TPR(k) = share of check-ins whose true venue is in the top k
        FPR(k) = (k - TPR(k)) / (V - 1)        (wrong venues inside the top k, over all wrong venues)
    AUC = mean over check-ins of 1 - (rank - 1) / (V - 1): the chance that the true venue is scored above a
    random wrong one. 0.5 = random guessing, 1 = always ranked first."""
    r = np.asarray(r, float)
    ks = np.unique(np.r_[np.arange(1, min(V, 50) + 1), np.round(np.geomspace(1, V, n_points)).astype(int), V])
    rs = np.sort(r)
    tpr = np.searchsorted(rs, ks, side="right") / len(r)
    fpr = (ks - tpr) / (V - 1)
    auc = float(np.mean(1 - (r - 1) / (V - 1)))
    return dict(k=ks.tolist(), fpr=np.round(fpr, 6).tolist(), tpr=np.round(tpr, 6).tolist(), auc=auc)
