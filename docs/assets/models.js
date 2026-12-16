// In-browser inference for the next-location models (no dependencies).
// Mirrors src/models/count_models.py and src/models/lstm_numpy.py for an anonymous visitor whose
// only history is the trip they build on the map. Weights are exported by src/export_web.py.

const DAY = 86400;

function view(buf, spec) {
  const T = { float32: Float32Array, int32: Int32Array, uint16: Uint16Array, int8: Int8Array }[spec.dtype];
  const n = spec.shape.reduce((a, b) => a * b, 1);
  return new T(buf, spec.offset, n);
}

// Binary weights; hosts that cannot serve .bin files get the same bytes as base64 JSON.
async function loadBin(stem) {
  const r = await fetch(`${stem}.bin`);
  if (r.ok) return r.arrayBuffer();
  const b64 = (await fetch(`${stem}.b64.json`).then(x => x.json())).data;
  const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  return bytes.buffer;
}

export class CityModel {
  static async load(base) {
    const [meta, venues, crowd, lstm] = await Promise.all([
      fetch(`${base}/meta.json`).then(r => r.json()),
      fetch(`${base}/venues.json`).then(r => r.json()),
      loadBin(`${base}/crowd`),
      loadBin(`${base}/lstm`),
    ]);
    return new CityModel(meta, venues, crowd, lstm);
  }

  // Staged loading for the website: map + Bayesian/Markov first, the LSTM weights after.
  static async loadBase(base) {
    const [meta, venues, crowd] = await Promise.all([
      fetch(`${base}/meta.json`).then(r => r.json()),
      fetch(`${base}/venues.json`).then(r => r.json()),
      loadBin(`${base}/crowd`),
    ]);
    const m = new CityModel(meta, venues, crowd, null);
    m.base = base;
    return m;
  }

  loadLSTM() {
    if (!this._lstmP) this._lstmP = loadBin(`${this.base}/lstm`).then(buf => this.attachLSTM(buf));
    return this._lstmP;
  }

  attachLSTM(buf) {
    const ll = this.meta.lstm_layout;
    this.L = {};
    for (const k of Object.keys(ll)) this.L[k] = view(buf, ll[k]);
    this.hasLSTM = true;
  }

  constructor(meta, venues, crowdBuf, lstmBuf) {
    this.meta = meta; this.venues = venues; this.V = meta.V;
    const cl = meta.crowd_layout;
    this.T = { indptr: view(crowdBuf, cl.T_indptr), indices: view(crowdBuf, cl.T_indices), counts: view(crowdBuf, cl.T_counts) };
    this.pop = view(crowdBuf, cl.pop);
    this.popHour = view(crowdBuf, cl.pop_hour);
    this.hasLSTM = false;
    if (lstmBuf) this.attachLSTM(lstmBuf);
    this.cfg = meta.lstm;
    this.private = Uint8Array.from(venues.private);
  }

  // ---------------------------------------------------------------- helpers
  transitionRow(prev) {
    const row = new Float32Array(this.V);
    let tot = 0;
    for (let j = this.T.indptr[prev]; j < this.T.indptr[prev + 1]; j++) {
      row[this.T.indices[j]] = this.T.counts[j]; tot += this.T.counts[j];
    }
    return [row, tot];
  }

  baseRow(hour, weekend) {
    const off = ((hour / 3 | 0) * 2 + weekend) * this.V;
    return this.popHour.subarray(off, off + this.V);
  }

  // trip: [{v, t}] with t in seconds; target: {t, hour, weekend}
  // Times are "local wall-clock seconds" (local time encoded as a UTC epoch), as in the training data.
  tripCounts(trip, target, tauDays, decayTransitions = false) {
    const V = this.V, prev = trip[trip.length - 1].v;
    const vis = new Float32Array(V), tr = new Float32Array(V), hv = new Float32Array(V), last = new Float64Array(V).fill(-1e18);
    trip.forEach((s, i) => {
      vis[s.v] += tauDays ? Math.exp(-(target.t - s.t) / (tauDays * DAY)) : 1;
      if ((new Date(s.t * 1000).getUTCHours() / 3 | 0) === (target.hour / 3 | 0)) hv[s.v] += 1;
      last[s.v] = Math.max(last[s.v], s.t);
      if (i + 1 < trip.length && s.v === prev)
        tr[trip[i + 1].v] += decayTransitions && tauDays ? Math.exp(-(target.t - trip[i + 1].t) / (tauDays * DAY)) : 1;
    });
    return { vis, tr, hv, last };
  }

  finish(P, maskPrivate = true) {
    let s = 0;
    for (let v = 0; v < this.V; v++) { if (maskPrivate && this.private[v]) P[v] = 0; P[v] = Math.max(P[v], 0); s += P[v]; }
    if (s > 0) for (let v = 0; v < this.V; v++) P[v] /= s;
    return P;
  }

  // ---------------------------------------------------------------- Markov-1 (your trip + crowd)
  // Not offered as a model of its own: it is one member of the ensemble.
  markov(trip, target, maskPrivate = true) {
    const [row, tot] = this.transitionRow(trip[trip.length - 1].v);
    const lam = this.meta.markov_lam ?? 0;
    const { tr } = this.tripCounts(trip, target, null);
    let un = 0; for (let v = 0; v < this.V; v++) un += tr[v];
    const P = new Float32Array(this.V);
    for (let v = 0; v < this.V; v++) {
      const G = tot > 0 ? row[v] / tot : this.pop[v];
      P[v] = (un > 0 ? lam * tr[v] / un + (1 - lam) * G : G) + 1e-3 * this.pop[v];
    }
    return this.finish(P, maskPrivate);
  }

  // ---------------------------------------------------------------- Bayesian hierarchical Markov
  bayes(trip, target, maskPrivate = true) {
    const { alpha, beta, gamma, w } = this.meta.bhm;
    const prev = trip[trip.length - 1].v;
    const [row, tot] = this.transitionRow(prev);
    const base = this.baseRow(target.hour, target.weekend);
    const { vis, tr } = this.tripCounts(trip, target, this.meta.bhm.tau || null, true);
    let M = 0, Nu = 0;
    for (let v = 0; v < this.V; v++) { M += vis[v]; Nu += tr[v]; }
    const P = new Float32Array(this.V);
    for (let v = 0; v < this.V; v++) {
      const G = (row[v] + beta * base[v]) / (tot + beta);
      const Q = (vis[v] + gamma * G) / (M + gamma);
      P[v] = (tr[v] + alpha * Q) / (Nu + alpha);
    }
    if (w > 0) {
      const d = this.distFrom(prev);
      for (let v = 0; v < this.V; v++) P[v] *= Math.pow(d[v] + 0.1, -w);
    }
    return this.finish(P, maskPrivate);
  }

  distFrom(v0) {
    const la = this.venues.lat, lo = this.venues.lon, d = new Float32Array(this.V);
    const r = Math.PI / 180, lat0 = la[v0] * r, lon0 = lo[v0] * r;
    for (let v = 0; v < this.V; v++) {
      if (la[v] === null) { d[v] = 50; continue; }
      const a = Math.sin((la[v] * r - lat0) / 2) ** 2 + Math.cos(lat0) * Math.cos(la[v] * r) * Math.sin((lo[v] * r - lon0) / 2) ** 2;
      d[v] = 12742 * Math.asin(Math.sqrt(Math.min(1, a)));
    }
    return d;
  }

  // ---------------------------------------------------------------- LSTM + Markov (gated copy head)
  lstm(trip, target, maskPrivate = true) {
    const c = this.cfg, Lw = this.L, V = this.V;
    const dv = c.dv, dh = c.dh, dc = c.dc, H = c.H, D = dv + dh + dc;
    const steps = trip.slice(-c.L);
    let h = new Float32Array(H), cell = new Float32Array(H);
    const z = new Float32Array(D + H), a = new Float32Array(4 * H);
    const sig = x => 0.5 * (1 + Math.tanh(0.5 * x));
    for (const s of steps) {
      const hour = new Date(s.t * 1000).getUTCHours(), cat = this.venues.cat[s.v];
      const sv = Lw.Ev_s[s.v];
      for (let k = 0; k < dv; k++) z[k] = Lw.Ev[s.v * dv + k] * sv;
      for (let k = 0; k < dh; k++) z[dv + k] = Lw.Eh[hour * dh + k];
      for (let k = 0; k < dc; k++) z[dv + dh + k] = Lw.Ec[cat * dc + k];
      z.set(h, D);
      a.set(Lw.b);
      for (let i = 0; i < D + H; i++) {
        const zi = z[i]; if (zi === 0) continue;
        const off = i * 4 * H;
        for (let j = 0; j < 4 * H; j++) a[j] += zi * Lw.W[off + j];
      }
      const hn = new Float32Array(H);
      for (let j = 0; j < H; j++) {
        const ig = sig(a[j]), fg = sig(a[H + j]), og = sig(a[2 * H + j]), gg = Math.tanh(a[3 * H + j]);
        cell[j] = fg * cell[j] + ig * gg;
        hn[j] = og * Math.tanh(cell[j]);
      }
      h = hn;
    }
    const last = trip[trip.length - 1];
    const gapH = (target.t - last.t) / 3600;
    let gb = 0; for (const e of c.gap_edges_h) if (gapH > e) gb++;
    const O = new Float32Array(H + c.dt + c.dw + c.dg + c.du);
    O.set(h, 0);
    O.set(Lw.Et.subarray(target.hour * c.dt, (target.hour + 1) * c.dt), H);
    O.set(Lw.Ew.subarray(target.weekend * c.dw, (target.weekend + 1) * c.dw), H + c.dt);
    O.set(Lw.Eg.subarray(gb * c.dg, (gb + 1) * c.dg), H + c.dt + c.dw);
    O.set(Lw.Eu_unknown, H + c.dt + c.dw + c.dg);
    const logits = new Float32Array(V);
    logits.set(Lw.bo);
    const acc = new Float32Array(V);
    for (let o = 0; o < O.length; o++) {
      const x = O[o]; if (x === 0) continue;
      const off = o * V;
      for (let v = 0; v < V; v++) acc[v] += x * Lw.Wo[off + v];
    }
    for (let v = 0; v < V; v++) logits[v] += acc[v] * Lw.Wo_s[v];
    // gated copy head over the trip; the fifth feature is the crowd Markov chain from the current place
    const NJ = Lw.cp.length;
    const gate = Float32Array.from(Lw.cp);
    for (let o = 0; o < O.length; o++) for (let j = 0; j < NJ; j++) gate[j] += O[o] * Lw.Wg[o * NJ + j];
    const { vis, tr, hv, last: lastT } = this.tripCounts(trip, target, c.copy_tau);
    const crowd = NJ > 4 ? this.transitionRow(last.v)[0] : null;
    for (let v = 0; v < V; v++) {
      const rec = lastT[v] < 0 ? 0 : Math.exp(-(target.t - lastT[v]) / (7 * DAY));
      logits[v] += gate[0] * Math.log1p(vis[v]) + gate[1] * Math.log1p(tr[v]) + gate[2] * Math.log1p(hv[v]) + gate[3] * rec;
      if (crowd) logits[v] += gate[4] * Math.log1p(crowd[v]);
    }
    let mx = -Infinity; for (let v = 0; v < V; v++) mx = Math.max(mx, logits[v]);
    const P = new Float32Array(V);
    for (let v = 0; v < V; v++) P[v] = Math.exp(logits[v] - mx);
    return this.finish(P, maskPrivate);
  }

  // ---------------------------------------------------------------- Ensemble: LSTM + Bayesian + Markov
  ensemble(trip, target, maskPrivate = true) {
    const w = this.meta.ensemble_w;            // {lstm, bayes, markov}, weights tuned on validation
    const A = this.lstm(trip, target, false), B = this.bayes(trip, target, false);
    const M = w.markov > 0 ? this.markov(trip, target, false) : null;
    const P = new Float32Array(this.V);
    let mx = -Infinity;
    for (let v = 0; v < this.V; v++) {
      P[v] = w.lstm * Math.log(A[v] + 1e-9) + w.bayes * Math.log(B[v] + 1e-9) + (M ? w.markov * Math.log(M[v] + 1e-9) : 0);
      mx = Math.max(mx, P[v]);
    }
    for (let v = 0; v < this.V; v++) P[v] = Math.exp(P[v] - mx);
    return this.finish(P, maskPrivate);
  }

  predict(model, trip, target, k = 10) {
    const P = this[model](trip, target);
    const idx = Array.from({ length: this.V }, (_, i) => i).filter(i => P[i] > 0);
    idx.sort((x, y) => P[y] - P[x]);
    return idx.slice(0, k).map(v => ({ v, p: P[v] }));
  }
}
