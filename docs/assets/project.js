import { CityModel } from "./models.js?v=m3";

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const CSS = getComputedStyle(document.documentElement);
const col = n => CSS.getPropertyValue(n).trim();
const esc = s => String(s).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const fmtH = h => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const state = { models: {} };

// ======================================================================= results
// Three models, each with Markov transitions built in. Metrics are at K = 5, 10, 20 (no top-1 numbers).
const BAYES = "Bayesian (hierarchical Markov)", LSTM = "LSTM + Markov", ENS = "Ensemble (LSTM + Bayesian + Markov)";
const MODELS = [BAYES, LSTM, ENS];
const SHORT = { [BAYES]: "Bayesian Markov", [LSTM]: "LSTM + Markov", [ENS]: "Ensemble + Markov" };
const FAMILY = m => m === ENS ? "--l-hybrid" : m === LSTM ? "--l-neural" : "--l-bayes";
const CITY_COL = { NYC: "--copper", TKY: "--l-markov", BLR: "--gold" };
const KS = [5, 10, 20];
let RESULTS = null;
const view = { city: null, k: 10, scale: "linear" };
const svgEl = (w, h, inner, label) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">${inner}</svg>`;
const pct = x => (100 * x).toFixed(1) + "%";
const row = (R, m) => R.metrics.find(r => r.model === m);

function renderResults(city) {
  view.city = city;
  $$("[data-rcity]").forEach(b => b.setAttribute("aria-checked", b.dataset.rcity === city));
  const R = RESULTS.cities[city], e = row(R, ENS), V = R.dataset.venues;
  $("#results-lead").innerHTML = `In ${R.name}, the ensemble has the place the person really went to in its top 5
    <strong>${pct(e["Accuracy@5"])}</strong> of the time, in its top 10 <strong>${pct(e["Accuracy@10"])}</strong> and in its top 20
    <strong>${pct(e["Accuracy@20"])}</strong>, out of ${V.toLocaleString()} venues. Markov transitions are inside all three models:
    the Bayesian model is a hierarchical Markov chain, the LSTM takes other people's transitions from the current place as an input,
    and the ensemble blends both with the Markov chain itself.`
    + (R.dataset.inst_test < 2000 ? ` ${esc(R.name)} is a small sample (${R.dataset.inst_test} test predictions), so gaps of a few
      points between models are within noise.` : "");
  renderMetrics(R);
  renderROC(R);
  // segments: accuracy in the top 10
  const S = R.segments, rv = S["Revisit (known place)"], ex = S["Explore (new place)"];
  $("#txt-seg").textContent = `${pct(rv.n / (rv.n + ex.n))} of next check-ins are places the person has been before. The ensemble has those in its top 10 ${pct(rv[ENS])} of the time; a place they have never visited, ${pct(ex[ENS])}.`;
  $("#chart-seg").innerHTML = groupBars([["Revisit", rv], ["New place", ex]], MODELS);
  // by hour
  const MIN_N = 25, HN = R.by_hour_n, HR = R.by_hour;
  const allKeys = Object.keys(HR[ENS]).map(Number).sort((a, b) => a - b);
  const keys = HN ? allKeys.filter(k => (HN[k] || 0) >= MIN_N) : allKeys;
  const vals = HR[ENS];
  const lo = keys.reduce((a, k) => vals[k] < vals[a] ? k : a, keys[0]), hi = keys.reduce((a, k) => vals[k] > vals[a] ? k : a, keys[0]);
  $("#txt-hour").textContent = `Accuracy in the top 10 by hour of the next check-in: the ensemble is best around ${fmtH(hi)} (${pct(vals[hi])}) and worst around ${fmtH(lo)} (${pct(vals[lo])}), when people have the most choices.${keys.length < allKeys.length ? ` Hours with fewer than ${MIN_N} test predictions are left out.` : ""}`;
  $("#chart-hour").innerHTML = lineChart(HR, keys, MODELS);
}

function renderMetrics(R) {
  const k = view.k;
  $("#k-seg").innerHTML = KS.map(x => `<button role="radio" aria-checked="${x === k}" data-k="${x}">Top ${x}</button>`).join("");
  $$("[data-k]").forEach(b => b.onclick = () => { view.k = +b.dataset.k; renderMetrics(R); });
  const groups = [["Accuracy", "Accuracy"], ["Precision", "Precision"], ["Recall", "Recall"]];
  const W = 980, H = 300, base = 250, top = 20, gw = 300, bw = 70, x0 = 40;
  const y = v => base - v * (base - top);
  let g = "";
  [0, .25, .5, .75, 1].forEach(t => g += `<line class="grid" x1="${x0}" x2="${W - 10}" y1="${y(t)}" y2="${y(t)}"/><text class="muted" x="${x0 - 8}" y="${y(t) + 4}" text-anchor="end">${t * 100}%</text>`);
  groups.forEach(([label, key], gi) => {
    const gx = x0 + 30 + gi * gw;
    MODELS.forEach((m, i) => {
      const v = row(R, m)[`${key}@${k}`], bx = gx + i * (bw + 8);
      g += `<rect x="${bx}" y="${y(v)}" width="${bw}" height="${base - y(v)}" rx="3" fill="${col(FAMILY(m))}"><title>${esc(SHORT[m])}: ${label}@${k} ${pct(v)}</title></rect>
        <text x="${bx + bw / 2}" y="${y(v) - 6}" text-anchor="middle" font-weight="${m === ENS ? 500 : 400}">${pct(v)}</text>`;
    });
    g += `<text x="${gx + (3 * bw + 16) / 2}" y="${base + 22}" text-anchor="middle" font-weight="500">${label} @${k}</text>`;
  });
  $("#chart-models").innerHTML = svgEl(W, H, g, `Accuracy, precision and recall in the top ${k}, ${R.name}`) + legend(MODELS);
  $("#cap-models").textContent = `Each model "predicts" the ${k} venues it ranks highest. Accuracy: share of the ${R.dataset.inst_test.toLocaleString()} test check-ins whose real next venue is in that list. Recall: the same per venue, averaged over venues, so rare places count as much as busy ones. Precision: of the times a venue was in a list, how often it really was the next stop, averaged over venues. A list of ${k} holds at most one right answer, so precision falls as K grows.`;
  $("#tbl-models").innerHTML = `<thead><tr><th>Model</th><th>Top K</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>AUC</th></tr></thead><tbody>` +
    MODELS.map(m => { const r = row(R, m);
      return KS.map((x, i) => `<tr class="${m === ENS ? "best" : ""}${x === k ? " cur" : ""}">${i === 0 ? `<td rowspan="3"><span class="sw" style="background:${col(FAMILY(m))}"></span>${esc(SHORT[m])}</td>` : ""}<td class="k">${x}</td><td>${pct(r[`Accuracy@${x}`])}</td><td>${pct(r[`Precision@${x}`])}</td><td>${pct(r[`Recall@${x}`])}</td>${i === 0 ? `<td rowspan="3">${r.AUC.toFixed(3)}</td>` : ""}</tr>`).join(""); }).join("") + "</tbody>";
}

// ROC of the rule "predict the top k venues", k = 1 .. V. FPR can be shown on a linear or a log axis.
function rocChart(series, label) {
  const W = 460, H = 400, L = 52, T = 14, S = 330, log = view.scale === "log", MINF = 1e-4;
  const x = f => L + (log ? (Math.log10(Math.max(f, MINF)) + 4) / 4 : f) * S, y = t => T + (1 - t) * S;
  let g = "";
  const ticks = log ? [1e-4, 1e-3, 1e-2, 1e-1, 1] : [0, .25, .5, .75, 1];
  ticks.forEach(t => g += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${T + S}"/><text class="muted" x="${x(t)}" y="${T + S + 18}" text-anchor="middle">${log ? (t >= .01 ? t : t.toExponential(0)) : t}</text>`);
  [0, .25, .5, .75, 1].forEach(t => g += `<line class="grid" x1="${L}" x2="${L + S}" y1="${y(t)}" y2="${y(t)}"/><text class="muted" x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${t}</text>`);
  // random guessing: TPR = FPR
  const diag = log ? Array.from({ length: 41 }, (_, i) => 10 ** (-4 + i / 10)).map(f => `${x(f)},${y(f)}`).join(" ") : `${x(0)},${y(0)} ${x(1)},${y(1)}`;
  g += `<polyline points="${diag}" fill="none" stroke="var(--stone)" stroke-dasharray="4 4" stroke-width="1.5"/>`;
  series.forEach(sr => {
    const pts = [[0, 0], ...sr.fpr.map((f, i) => [f, sr.tpr[i]])].filter(([f]) => !log || f >= MINF).map(([f, t]) => `${x(f).toFixed(1)},${y(t).toFixed(1)}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${sr.color}" stroke-width="${sr.bold ? 3 : 2}" stroke-linejoin="round"><title>${esc(sr.name)}: AUC ${sr.auc.toFixed(4)}</title></polyline>`;
  });
  g += `<text class="muted" x="${L + S / 2}" y="${H - 6}" text-anchor="middle">False positive rate${log ? " (log scale)" : ""}</text>
    <text class="muted" transform="translate(14 ${T + S / 2}) rotate(-90)" text-anchor="middle">True positive rate</text>`;
  const leg = `<p class="sub" style="font-size:13px;color:var(--ink-3);display:flex;gap:12px;flex-wrap:wrap;margin:6px 0 0">` +
    series.map(sr => `<span><span class="sw" style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${sr.color};margin-right:5px"></span>${esc(sr.name)}, AUC ${sr.auc.toFixed(3)}</span>`).join("") +
    `<span><span style="display:inline-block;width:14px;border-top:2px dashed var(--stone);margin-right:5px;vertical-align:3px"></span>Random, AUC 0.5</span></p>`;
  return svgEl(W, H, g, label) + leg;
}

function renderROC(R) {
  $("#scale-seg").innerHTML = ["linear", "log"].map(sc => `<button role="radio" aria-checked="${view.scale === sc}" data-scale="${sc}">${sc === "linear" ? "Linear" : "Log scale"}</button>`).join("");
  const ens = MODELS.map(m => ({ name: SHORT[m], color: col(FAMILY(m)), bold: m === ENS, ...R.roc[m] }));
  $("#roc-lead").innerHTML = `Each test check-in has one right venue and ${(R.dataset.venues - 1).toLocaleString()} wrong ones. Predicting the top
    <i>k</i> venues and sweeping <i>k</i> from 1 to all of them traces the ROC curve: true positive rate (the right venue is in the list)
    against false positive rate (share of wrong venues in the list). AUC is the chance that the right venue is scored above a random
    wrong one, so 0.5 is guessing and 1 is perfect. Because a city has thousands of venues, every curve climbs almost straight up;
    the log scale spreads out the start, where the models differ.`;
  $$("[data-scale]").forEach(b => b.onclick = () => { view.scale = b.dataset.scale; renderROC(RESULTS.cities[view.city]); });
  $("#roc-city-h").textContent = `${R.name}: the three models`;
  $("#chart-roc").innerHTML = rocChart(ens, `ROC curves of the three models in ${R.name}`);
  $("#cap-roc").textContent = `${R.dataset.inst_test.toLocaleString()} test check-ins, ${R.dataset.venues.toLocaleString()} venues.`;
  const cities = Object.entries(RESULTS.cities).map(([c, r]) => ({ name: r.name, color: col(CITY_COL[c] || "--umber"), bold: c === view.city, ...r.roc[ENS] }));
  $("#chart-roc-cities").innerHTML = rocChart(cities, "ROC curves of the ensemble in each city");
  $("#cap-roc-cities").textContent = "Bangalore has 345 venues against 5,113 in New York and 7,858 in Tokyo, so each wrong venue is a bigger share of the total there.";
  const C = Object.values(RESULTS.cities);
  $("#tbl-auc").innerHTML = `<thead><tr><th>AUC</th>${C.map(r => `<th>${esc(r.name)}</th>`).join("")}</tr></thead><tbody>` +
    MODELS.map(m => `<tr class="${m === ENS ? "best" : ""}"><td><span class="sw" style="background:${col(FAMILY(m))}"></span>${esc(SHORT[m])}</td>${C.map(r => `<td>${r.roc[m].auc.toFixed(4)}</td>`).join("")}</tr>`).join("") + "</tbody>";
}

function groupBars(groups, models) {
  const W = 300, H = 170, bw = 30, gap = 40;
  let g = `<line class="grid" x1="0" x2="${W}" y1="140" y2="140"/>`;
  groups.forEach(([label, seg], gi) => {
    const x0 = 10 + gi * (models.length * bw + gap);
    models.forEach((m, i) => { const v = seg[m], h = 120 * v;
      g += `<rect x="${x0 + i * bw}" y="${140 - h}" width="${bw - 4}" height="${h}" rx="2" fill="${col(FAMILY(m))}"><title>${esc(SHORT[m])}: ${pct(v)}</title></rect>`;
      if (m === ENS) g += `<text x="${x0 + i * bw + (bw - 4) / 2}" y="${134 - h}" text-anchor="middle" font-weight="700">${pct(v)}</text>`; });
    g += `<text class="muted" x="${x0}" y="158">${label}</text>`;
  });
  return svgEl(W, H, g, "Accuracy in the top 10 for revisits and new places") + legend(models);
}
function lineChart(HR, keys, models) {
  const W = 300, H = 160, x = k => 20 + (k / 22) * 270, y = v => 140 - v * 130;
  let g = `<line class="grid" x1="20" x2="290" y1="140" y2="140"/>`;
  [0, 6, 12, 18].forEach(k => g += `<text class="muted" x="${x(k)}" y="156" text-anchor="middle">${fmtH(k)}</text>`);
  models.forEach(m => { const pts = keys.map(k => `${x(k)},${y(HR[m][k])}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${col(FAMILY(m))}" stroke-width="${m === ENS ? 3 : 2}"><title>${esc(SHORT[m])}</title></polyline>`; });
  return svgEl(W, H, g, "Accuracy in the top 10 by hour of day") + legend(models);
}
const legend = models => `<p class="sub" style="font-size:13px;color:var(--ink-3);display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 0">` +
  models.map(m => `<span><span class="sw" style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col(FAMILY(m))};margin-right:5px"></span>${esc(SHORT[m])}</span>`).join("") + "</p>";

function renderCityButtons(active) {
  const box = document.querySelector(".seg.small");
  box.innerHTML = Object.entries(RESULTS.cities).map(([c, r]) => `<button role="radio" aria-checked="${c === active}" data-rcity="${c}">${esc(r.name)}</button>`).join("");
  $$("[data-rcity]").forEach(b => b.onclick = () => { renderResults(b.dataset.rcity); renderReplay(b.dataset.rcity); });
}

// ======================================================================= replay
const REPLAY = {};
async function renderReplay(city, idx = 0) {
  if (!REPLAY[city]) REPLAY[city] = await fetch(`data/${city}/replay.json`).then(r => r.json());
  const m = state.models[city] || (state.models[city] = await CityModel.loadBase(`data/${city}`));
  const trips = REPLAY[city], V = m.venues;
  const sel = $("#replay-sel");
  sel.innerHTML = trips.map((t, i) => `<option value="${i}" ${i === idx ? "selected" : ""}>${m.meta.name}, ${t.day}, ${t.steps.length} moves (#${t.id})</option>`).join("");
  sel.onchange = () => renderReplay(city, +sel.value);
  const t = trips[idx];
  const stops = [t.steps[0].frm, ...t.steps.map(s => s.to)];
  // mini map
  const la = stops.map(v => V.lat[v]), lo = stops.map(v => V.lon[v]);
  const pad = 0.004, [a, b, c2, d] = [Math.min(...la) - pad, Math.max(...la) + pad, Math.min(...lo) - pad, Math.max(...lo) + pad];
  const k = Math.cos(((a + b) / 2) * Math.PI / 180), span = Math.max(b - a, (d - c2) * k);
  const P = v => [20 + ((V.lon[v] - c2) * k / span) * 320, 340 - ((V.lat[v] - a) / span) * 320];
  let g = `<polyline points="${stops.map(v => P(v).join(",")).join(" ")}" fill="none" stroke="${col("--trip")}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
  stops.forEach((v, i) => { const [x, y] = P(v); g += `<circle cx="${x}" cy="${y}" r="7" fill="#FDFAF5" stroke="${col("--trip")}" stroke-width="2"><title>${esc(V.name[v])}</title></circle><text x="${x + 11}" y="${y + 4}">${i + 1}</text>`; });
  $("#replay-map").innerHTML = g;
  const RK = { ens: ["Ensemble + Markov", "--l-hybrid"], lstm: ["LSTM + Markov", "--l-neural"], bayes: ["Bayesian Markov", "--l-bayes"] };
  $("#replay-steps").innerHTML = t.steps.map((s, i) => {
    const top5 = s.rank.ens <= 5;
    return `<li><div class="hd"><span>${i + 1} → ${i + 2}: <b>${esc(V.name[s.frm])}</b> to <b>${esc(V.name[s.to])}</b> at ${fmtH(s.hour)}</span>
      <span class="${top5 ? "hit" : "miss"}">${top5 ? `In the ensemble's top 5 (rank ${Math.round(s.rank.ens)})` : `Not in the top 5 (rank ${Math.round(s.rank.ens)})`}</span></div>
      <p class="tops">Top 5: ${s.top.map(v => `<span class="${v === s.to ? "ok" : ""}">${esc(V.name[v])}</span>`).join(", ")}</p>
      <div class="ranks">${Object.entries(RK).map(([key, [nm, c]]) => `<span style="--c:${col(c)}">${nm}: rank ${Math.round(s.rank[key]).toLocaleString()}</span>`).join("")}</div></li>`;
  }).join("");
}

// ======================================================================= boot
(async () => {
  RESULTS = await fetch("data/results.json").then(r => r.json());
  const fromHash = { "#tokyo": "TKY", "#bangalore": "BLR" }[location.hash.toLowerCase()];
  const startCity = RESULTS.cities[fromHash] ? fromHash : Object.keys(RESULTS.cities)[0];
  renderCityButtons(startCity);
  const n = Object.values(RESULTS.cities).reduce((a, c) => a + c.dataset.checkins, 0);
  $("#n-checkins").textContent = n.toLocaleString();
  renderResults(startCity);
  renderReplay(startCity);
  if (location.hash.length > 1 && !fromHash) document.querySelector(location.hash)?.scrollIntoView();
})();
