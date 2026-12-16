"""
Check that the browser models (docs/assets/models.js) give the same predictions as the Python models.

For random demo trips it compares
  1. Python reference (float32 weights)  vs  Python with the int8-quantised export  -> quantisation error
  2. Python with exported weights        vs  JavaScript (Node)                      -> implementation parity
on the top-10 lists of the three site models: LSTM + Markov, Bayesian (hierarchical Markov) and the Ensemble
(LSTM + Bayesian + Markov), plus the Markov member the ensemble uses.
    python scripts/parity_test.py NYC
"""
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from config import RES_DIR, WEB_DATA  # noqa: E402

DAY = 86400.0
city = sys.argv[1] if len(sys.argv) > 1 else "NYC"
meta = json.load(open(WEB_DATA / city / "meta.json"))
ven = json.load(open(WEB_DATA / city / "venues.json"))
V = meta["V"]
cat = np.array(ven["cat"])
priv = np.array(ven["private"], bool)


def load_bin(path, layout):
    buf = open(path, "rb").read()
    return {k: np.frombuffer(buf, dtype=s["dtype"], count=int(np.prod(s["shape"])), offset=s["offset"]).reshape(s["shape"])
            for k, s in layout.items()}


crowd = load_bin(WEB_DATA / city / "crowd.bin", meta["crowd_layout"])
L = load_bin(WEB_DATA / city / "lstm.bin", meta["lstm_layout"])
q = dict(L)
q["Ev"] = L["Ev"].astype(np.float32) * L["Ev_s"][:, None]
q["Wo"] = L["Wo"].astype(np.float32) * L["Wo_s"][None, :]
q["Eu_last"] = L["Eu_unknown"]
fl = pickle.load(open(RES_DIR / city / "three" / "lstm_test.pkl", "rb"))["p"]
fl = dict(fl, Eu_last=fl["Eu"][-1])
cfg = meta["lstm"]


def trip_feats(trip, tgt, tau, decay_tr=False):
    prev = trip[-1][0]
    vis, tr, hv = np.zeros(V), np.zeros(V), np.zeros(V)
    last = np.full(V, -1e18)
    for i, (v, t) in enumerate(trip):
        vis[v] += np.exp(-(tgt["t"] - t) / (tau * DAY)) if tau else 1
        if (t // 3600 % 24) // 3 == tgt["hour"] // 3:
            hv[v] += 1
        last[v] = max(last[v], t)
        if i + 1 < len(trip) and v == prev:
            tr[trip[i + 1][0]] += np.exp(-(tgt["t"] - trip[i + 1][1]) / (tau * DAY)) if (decay_tr and tau) else 1
    return vis, tr, hv, last


def lstm_py(p, trip, tgt, mask=True):
    H = cfg["H"]
    sig = lambda x: 0.5 * (1 + np.tanh(0.5 * x))
    h, c = np.zeros(H, np.float32), np.zeros(H, np.float32)
    for v, t in trip[-cfg["L"]:]:
        x = np.concatenate([p["Ev"][v], p["Eh"][int(t // 3600 % 24)], p["Ec"][cat[v]], h])
        a = x @ p["W"] + p["b"]
        c = sig(a[H:2 * H]) * c + sig(a[:H]) * np.tanh(a[3 * H:])
        h = sig(a[2 * H:3 * H]) * np.tanh(c)
    gb = int(np.searchsorted(cfg["gap_edges_h"], (tgt["t"] - trip[-1][1]) / 3600))
    O = np.concatenate([h, p["Et"][tgt["hour"]], p["Ew"][tgt["weekend"]], p["Eg"][gb], p["Eu_last"]])
    vis, tr, hv, last = trip_feats(trip, tgt, cfg["copy_tau"])
    feats = [np.log1p(vis), np.log1p(tr), np.log1p(hv), np.exp(-(tgt["t"] - last) / (7 * DAY))]
    if len(p["cp"]) > 4:                                  # Markov copy feature: crowd transitions from the last stop
        feats.append(np.log1p(crowd_row(trip[-1][0])))
    F = np.stack(feats)
    lg = O @ p["Wo"] + p["bo"] + (p["cp"] + O @ p["Wg"]) @ F
    P = np.exp(lg - lg.max())
    if mask:
        P[priv] = 0
    return P / P.sum()


lat = np.array([np.nan if x is None else x for x in ven["lat"]])
lon = np.array([np.nan if x is None else x for x in ven["lon"]])


def dist_from(v0):
    r = np.pi / 180
    a = np.sin((lat * r - lat[v0] * r) / 2) ** 2 + np.cos(lat[v0] * r) * np.cos(lat * r) * np.sin((lon * r - lon[v0] * r) / 2) ** 2
    d = 12742 * np.arcsin(np.sqrt(np.minimum(1, a)))
    return np.where(np.isnan(d), 50.0, d)


def crowd_row(prev):
    ip = crowd["T_indptr"]
    row = np.zeros(V); row[crowd["T_indices"][ip[prev]:ip[prev + 1]]] = crowd["T_counts"][ip[prev]:ip[prev + 1]]
    return row


def markov_py(trip, tgt, mask=True):
    row = crowd_row(trip[-1][0]); tot = row.sum()
    G = row / tot if tot > 0 else crowd["pop"].astype(float)
    _, tr, _, _ = trip_feats(trip, tgt, None)
    lam = meta.get("markov_lam", 0)
    P = (lam * tr / tr.sum() + (1 - lam) * G if tr.sum() > 0 else G) + 1e-3 * crowd["pop"]
    if mask:
        P[priv] = 0
    return P / P.sum()


def ensemble_py(p, trip, tgt):
    w = meta["ensemble_w"]
    L = w["lstm"] * np.log(lstm_py(p, trip, tgt, False) + 1e-9) + w["bayes"] * np.log(bayes_py(trip, tgt, False) + 1e-9)
    if w["markov"] > 0:
        L = L + w["markov"] * np.log(markov_py(trip, tgt, False) + 1e-9)
    P = np.exp(L - L.max()); P[priv] = 0
    return P / P.sum()


def bayes_py(trip, tgt, mask=True):
    b = meta["bhm"]
    prev = trip[-1][0]
    ip = crowd["T_indptr"]
    row = np.zeros(V); row[crowd["T_indices"][ip[prev]:ip[prev + 1]]] = crowd["T_counts"][ip[prev]:ip[prev + 1]]
    base = crowd["pop_hour"].reshape(-1, V)[(tgt["hour"] // 3) * 2 + tgt["weekend"]]
    vis, tr, _, _ = trip_feats(trip, tgt, b["tau"], decay_tr=True)
    G = (row + b["beta"] * base) / (row.sum() + b["beta"])
    Q = (vis + b["gamma"] * G) / (vis.sum() + b["gamma"])
    P = (tr + b["alpha"] * Q) / (tr.sum() + b["alpha"])
    if b["w"] > 0:                                        # power-law distance prior from the current venue
        P = P * (dist_from(prev) + 0.1) ** (-b["w"])
    if mask:
        P[priv] = 0
    return P / P.sum()


rng = np.random.default_rng(0)
public = np.where(~priv)[0]
weights = np.array(ven["n"])[public] / np.sum(np.array(ven["n"])[public])
trips = []
for _ in range(12):
    n = int(rng.integers(1, 6)); start = int(rng.integers(7, 20)); wk = int(rng.integers(0, 2))
    day = 1352851200 if wk == 0 else 1353110400          # 2012-11-14 / 2012-11-17 00:00 "local" epoch
    vs = rng.choice(public, n, p=weights)
    trip = [(int(v), day + (start + i) * 3600) for i, v in enumerate(vs)]
    th = start + n
    trips.append(dict(trip=trip, target=dict(t=day + th * 3600, hour=th % 24, weekend=wk)))

top = lambda P, k=10: list(np.argsort(-P, kind="stable")[:k])
js_in = json.dumps([dict(trip=[dict(v=v, t=t) for v, t in tr["trip"]], target=tr["target"]) for tr in trips])
node = subprocess.run(["node", str(ROOT / "scripts" / "parity_runner.mjs"), str(WEB_DATA / city)], input=js_in,
                      capture_output=True, text=True, check=True)
js = json.loads(node.stdout)
ov = lambda a, b: len(set(a) & set(b)) / len(a)
res = {"quant_lstm": [], "js_lstm": [], "js_bayes": [], "js_markov": [], "js_ensemble": [], "js_lstm_p_maxdiff": []}
for tr, j in zip(trips, js):
    Pf = lstm_py(fl, tr["trip"], tr["target"]); Pq = lstm_py(q, tr["trip"], tr["target"])
    res["quant_lstm"].append(ov(top(Pf), top(Pq)))
    res["js_lstm"].append(ov(top(Pq), [x["v"] for x in j["lstm"]]))
    res["js_lstm_p_maxdiff"].append(max(abs(Pq[x["v"]] - x["p"]) for x in j["lstm"]))
    res["js_bayes"].append(ov(top(bayes_py(tr["trip"], tr["target"])), [x["v"] for x in j["bayes"]]))
    res["js_markov"].append(ov(top(markov_py(tr["trip"], tr["target"])), [x["v"] for x in j["markov"]]))
    res["js_ensemble"].append(ov(top(ensemble_py(q, tr["trip"], tr["target"])), [x["v"] for x in j["ensemble"]]))
for k, v in res.items():
    print(f"{k:22s} mean={np.mean(v):.4f} min={np.min(v):.4f}")
