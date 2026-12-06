"""
Export trained models and results for the static website (docs/).

Per city -> docs/data/<city>/
  meta.json     categories, map bounds, landmarks, model hyper-parameters, binary layout
  venues.json   name, category, coordinates, popularity (private homes: no coordinates, never shown)
  crowd.bin     crowd transition counts (CSR) + time-of-day popularity -> Markov & Bayesian models in JS
  lstm.bin      LSTM weights, int8-quantised per column/row with float32 scales
  replay.json   anonymised test trajectories with the stacked model's predictions (hour + weekday only)
Global -> docs/data/results.json (all metrics, ablations, segments, curves, dataset stats)

Privacy: venues in private categories (homes, residential buildings) keep no coordinates in the export and
are masked out of every prediction shown on the site; replay trips contain no user ids or dates.
"""
import json
import pickle

import numpy as np
import pandas as pd

from config import CITIES, CITY_NAME, DATA_PROC, RES_DIR, WEB_DATA
from metrics import metrics_from_ranks
from models.common import Data, Split
from models.stats import get_stats

BEST = "GBDT re-ranker (stacked)"
LIVE = ["Markov-1 (global)", "Bayesian hierarchical Markov", "LSTM", "Ensemble (LSTM × Bayesian)"]


class Bin:
    """Append typed arrays to one binary blob and record their layout."""

    def __init__(self):
        self.parts, self.layout, self.off = [], {}, 0

    def add(self, name, arr, dtype, **extra):
        a = np.ascontiguousarray(np.asarray(arr), dtype=dtype)
        pad = (-self.off) % 4
        if pad:
            self.parts.append(b"\0" * pad); self.off += pad
        self.layout[name] = dict(offset=self.off, dtype=np.dtype(dtype).name, shape=list(a.shape), **extra)
        self.parts.append(a.tobytes()); self.off += a.nbytes

    def write(self, path):
        with open(path, "wb") as f:
            f.write(b"".join(self.parts))
        return self.layout


def quantize(W, axis):
    """Symmetric int8 quantisation with one float32 scale per slice along `axis`."""
    s = np.abs(W).max(axis=axis, keepdims=True) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.round(W / s), -127, 127).astype(np.int8)
    return q, s.squeeze(axis).astype(np.float32)


def export_city(city):
    out = WEB_DATA / city
    out.mkdir(parents=True, exist_ok=True)
    d = Data(city)
    st = Split(d, ["train", "val"], "test")
    s = get_stats(st)
    hp = json.load(open(RES_DIR / city / "hyperparameters.json"))["hyperparameters"]
    v = d.venues
    private = v["private"].astype(bool).to_numpy()

    venues = {
        "name": np.where(private, "Private home", v["venueName"]).tolist(),
        "cat": v["c"].astype(int).tolist(),
        "lat": [None if p else round(float(x), 5) for p, x in zip(private, v["lat"])],
        "lon": [None if p else round(float(x), 5) for p, x in zip(private, v["lon"])],
        "n": v["n"].astype(int).tolist(),
        "landmark": (v["landmark"] != "").astype(int).tolist(),
        "private": private.astype(int).tolist(),
    }
    json.dump(venues, open(out / "venues.json", "w"), separators=(",", ":"))

    # ---- crowd statistics (train + val) ------------------------------------------------------
    T = s["T"].tocsr()
    b = Bin()
    b.add("T_indptr", T.indptr, np.int32)
    b.add("T_indices", T.indices, np.uint16 if d.V < 65535 else np.int32)
    b.add("T_counts", np.minimum(T.data, 65535), np.uint16)
    b.add("pop", s["pop"], np.float32)
    b.add("pop_hour", s["pop_hour"], np.float32)
    crowd_layout = b.write(out / "crowd.bin")

    # ---- LSTM --------------------------------------------------------------------------------
    lst = pickle.load(open(RES_DIR / city / "lstm_test.pkl", "rb"))
    p, cfg = lst["p"], lst["cfg"]
    b = Bin()
    q, sc = quantize(p["Ev"], 1); b.add("Ev", q, np.int8, scale="Ev_s"); b.add("Ev_s", sc, np.float32)
    q, sc = quantize(p["Wo"], 0); b.add("Wo", q, np.int8, scale="Wo_s"); b.add("Wo_s", sc, np.float32)
    for k in ("Eh", "Ec", "W", "b", "Et", "Ew", "Eg", "bo", "cp", "Wg"):
        b.add(k, p[k], np.float32)
    b.add("Eu_unknown", p["Eu"][-1], np.float32)          # only the "unknown user" embedding is shipped
    lstm_layout = b.write(out / "lstm.bin")

    # ---- landmarks / map --------------------------------------------------------------------
    lm = v[(v["landmark"] != "") & ~private].sort_values("n", ascending=False)
    pub = v[~private]
    meta = dict(
        city=city, name=CITY_NAME[city], V=d.V, C=d.C,
        categories=d.cats["venueCategory"].tolist(),
        bounds=[float(pub["lat"].quantile(0.02)), float(pub["lon"].quantile(0.02)),
                float(pub["lat"].quantile(0.98)), float(pub["lon"].quantile(0.98))],
        landmarks=[dict(v=int(r.v), name=r.venueName) for r in lm.itertuples()],
        bhm=dict(alpha=hp["bhm_alpha"], beta=hp["bhm_beta"], gamma=hp["bhm_gamma"], w=hp["bhm_w"], tau=hp["bhm_tau"]),
        ensemble_w=hp["ensemble_w_lstm"], lstm=dict(cfg, copy_tau=lst["copy_tau"], L=32,
                                                    gap_edges_h=[0.25, 0.5, 1, 2, 4, 8]),
        crowd_layout=crowd_layout, lstm_layout=lstm_layout,
        n_checkins=int(len(d.checkins)), n_users=int(d.U),
    )
    json.dump(meta, open(out / "meta.json", "w"), separators=(",", ":"))

    # ---- replay: anonymised public test trajectories ---------------------------------------------
    R = pd.read_pickle(RES_DIR / city / "test_ranks.pkl")
    tops = np.load(RES_DIR / city / "test_top10.npz")
    top_best = tops[BEST]
    R["i"] = np.arange(len(R))
    R["sess"] = d.inst.loc[d.inst.split == "test", "session"].to_numpy()
    priv_v = set(np.where(private)[0])
    ok = R.groupby("sess").filter(lambda g: len(g) >= 4 and not (set(g.prev_v) | set(g.target_v)) & priv_v)
    rng = np.random.default_rng(11)
    sess = rng.choice(ok["sess"].unique(), min(40, ok["sess"].nunique()), replace=False)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    trips = []
    for j, sid in enumerate(sess):
        g = ok[ok.sess == sid].sort_values("t").head(8)
        steps = []
        for r in g.itertuples():
            top = [int(x) for x in top_best[r.i][:5] if x not in priv_v][:5]
            rank = {key: float(R.at[r.Index, f"rank::{name}"]) for key, name in
                    [("gbdt", BEST), ("bayes", "Bayesian hierarchical Markov"), ("lstm", "LSTM"),
                     ("markov", "Markov-1 (global)")]}
            steps.append(dict(frm=int(r.prev_v), to=int(r.target_v), hour=int(r.hour), top=top, rank=rank))
        trips.append(dict(id=j + 1, day=days[int(g["dow"].iloc[0])], steps=steps))
    # show the clearest examples first (most steps the re-ranker got into its top 5), misses included
    trips.sort(key=lambda t: -np.mean([s["rank"]["gbdt"] <= 5 for s in t["steps"]]))
    for j, t in enumerate(trips):
        t["id"] = j + 1
    json.dump(trips, open(out / "replay.json", "w"), separators=(",", ":"))
    print(f"{city}: exported {d.V} venues, crowd.bin {sum(1 for _ in crowd_layout)} arrays, "
          f"lstm.bin {(out / 'lstm.bin').stat().st_size / 1e6:.2f} MB, {len(trips)} replay trips")


def results_json():
    # cities whose raw results aren't on this machine keep their previously exported entry
    old = WEB_DATA / "results.json"
    res = json.load(open(old)) if old.exists() else {"cities": {}}
    for city in CITIES:
        rd = RES_DIR / city
        if not (rd / "test_ranks.pkl").exists():
            continue
        log = json.load(open(DATA_PROC / city / "preprocess_log.json"))
        hp = json.load(open(rd / "hyperparameters.json"))["hyperparameters"]
        tv = pd.read_csv(rd / "test_metrics_venue.csv")
        tc = pd.read_csv(rd / "test_metrics_category.csv")
        R = pd.read_pickle(rd / "test_ranks.pkl")
        models = tv["model"].tolist()
        seg = {}
        for sname, mask in {"Revisit (known place)": R["revisit"].to_numpy(),
                            "Explore (new place)": ~R["revisit"].to_numpy(),
                            "New users": R["cold_user"].to_numpy()}.items():
            seg[sname] = {"n": int(mask.sum()),
                          **{m: metrics_from_ranks(R.loc[mask, f"rank::{m}"])["Acc@1"] for m in models}}
        hour = {m: (R[f"rank::{m}"] <= 1).groupby(R["hour"] // 2 * 2).mean().round(4).to_dict()
                for m in [BEST, "LSTM", "Bayesian hierarchical Markov", "Markov-1 (global)"]}
        res["cities"][city] = dict(
            name=CITY_NAME[city], dataset=log, hyperparameters=hp,
            venue=tv.round(4).to_dict("records"), category=tc.round(4).to_dict("records"),
            ablation=pd.read_csv(rd / "ranker_ablation.csv").round(4).to_dict("records"),
            importance=pd.read_csv(rd / "ranker_feature_importance.csv").head(12).round(5).to_dict("records"),
            lstm_curve=pd.read_csv(rd / "lstm_history_val.csv").round(4).to_dict("records"),
            segments=seg, by_hour=hour,
            by_hour_n={int(k): int(v) for k, v in (R["hour"] // 2 * 2).value_counts().sort_index().items()})
    res["cities"] = {c: res["cities"][c] for c in CITIES if c in res["cities"]}   # keep NYC, TKY, BLR order
    json.dump(res, open(WEB_DATA / "results.json", "w"), indent=1, default=float)
    # the map builds its city switch from this list
    cities = [dict(code=c, name=CITY_NAME[c]) for c in CITIES if (WEB_DATA / c / "meta.json").exists()]
    json.dump(cities, open(WEB_DATA / "cities.json", "w"), indent=1)
    print("wrote results.json and cities.json:", [c["code"] for c in cities])


if __name__ == "__main__":
    for c in CITIES:
        if (RES_DIR / c / "lstm_test.pkl").exists():
            export_city(c)
    results_json()
