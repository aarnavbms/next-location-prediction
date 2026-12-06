import { CityModel } from "./models.js?v=blr1";

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const CSS = getComputedStyle(document.documentElement);
const col = n => CSS.getPropertyValue(n).trim();
const esc = s => String(s).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const fmtH = h => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;
const state = { models: {} };

// ======================================================================= results
const FAMILY = m => /GBDT|Ensemble/.test(m) ? "--l-hybrid" : /LSTM/.test(m) ? "--l-neural" : /Bayes/.test(m) ? "--l-bayes" : /Markov/.test(m) ? "--l-markov" : "--l-base";
let RESULTS = null;
const svgEl = (w, h, inner, label) => `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="${esc(label)}">${inner}</svg>`;
const pct = x => (100 * x).toFixed(1) + "%";

function renderResults(city) {
  $$("[data-rcity]").forEach(b => b.setAttribute("aria-checked", b.dataset.rcity === city));
  const R = RESULTS.cities[city];
  const rows = [...R.venue].sort((a, b) => b.MRR - a.MRR);
  const best = rows[0], mk = R.venue.find(r => r.model === "Markov-1 (global)"), pop = R.venue.find(r => r.model === "Most popular");
  const cat = R.category.find(r => r.model === best.model);
  $("#results-lead").innerHTML = `In ${R.name}, the stacked re-ranker puts the right venue first <strong>${pct(best["Acc@1"])}</strong> of the time and in its
    top 10 <strong>${pct(best["Acc@10"])}</strong> of the time, out of ${R.dataset.venues.toLocaleString()} venues. A plain Markov chain gets
    ${pct(mk["Acc@1"])} and popularity alone ${pct(pop["Acc@1"])}. Predicting just the category of the next place, it is right ${pct(cat["Acc@1"])} of the time.`
    + (R.dataset.inst_test < 2000 ? ` ${esc(R.name)} is a small sample (${R.dataset.inst_test} test predictions), so gaps under about
      ${Math.round(196 * Math.sqrt(best["Acc@1"] * (1 - best["Acc@1"]) / R.dataset.inst_test))} points between models are within noise.` : "");
  // bar chart: Acc@1 solid, Acc@10 light
  const W = 980, left = 230, bw = 640, rh = 28, top = 10, H = top + rows.length * rh + 30;
  const x = v => left + v * bw;
  let g = "";
  [0, .25, .5, .75, 1].forEach(t => g += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${top + rows.length * rh}"/><text class="muted" x="${x(t)}" y="${H - 8}" text-anchor="middle">${t * 100}%</text>`);
  rows.forEach((r, i) => {
    const y = top + i * rh, c = col(FAMILY(r.model));
    g += `<text x="${left - 10}" y="${y + 17}" text-anchor="end" font-weight="${i === 0 ? 500 : 400}">${esc(r.model)}</text>
      <rect x="${left}" y="${y + 5}" width="${x(r["Acc@10"]) - left}" height="16" rx="3" fill="${c}" opacity=".28"><title>${esc(r.model)}: Acc@10 ${pct(r["Acc@10"])}</title></rect>
      <rect x="${left}" y="${y + 5}" width="${x(r["Acc@1"]) - left}" height="16" rx="3" fill="${c}"><title>${esc(r.model)}: Acc@1 ${pct(r["Acc@1"])}</title></rect>
      <text class="muted" x="${x(r["Acc@10"]) + 8}" y="${y + 17}">${pct(r["Acc@1"])} first, ${pct(r["Acc@10"])} in top 10</text>`;
  });
  $("#chart-models").innerHTML = svgEl(W, H, g, `Accuracy of each model in ${R.name}`);
  $("#cap-models").textContent = `Solid bar: true venue ranked first (Acc@1). Light bar: true venue in the top 10. ${R.dataset.inst_test.toLocaleString()} test predictions from ${R.dataset.test_start} on. Colour shows the model family.`;
  $("#tbl-models").innerHTML = `<thead><tr><th>Model</th><th>Acc@1</th><th>Acc@5</th><th>Acc@10</th><th>MRR</th><th>NDCG@10</th><th>Category Acc@1</th></tr></thead><tbody>` +
    rows.map((r, i) => { const c = R.category.find(x => x.model === r.model);
      return `<tr class="${i === 0 ? "best" : ""}"><td><span class="sw" style="background:${col(FAMILY(r.model))}"></span>${esc(r.model)}</td><td>${r["Acc@1"].toFixed(3)}</td><td>${r["Acc@5"].toFixed(3)}</td><td>${r["Acc@10"].toFixed(3)}</td><td>${r.MRR.toFixed(3)}</td><td>${r["NDCG@10"].toFixed(3)}</td><td>${c["Acc@1"].toFixed(3)}</td></tr>`; }).join("") + "</tbody>";

  // segments
  const S = R.segments, rv = S["Revisit (known place)"], ex = S["Explore (new place)"];
  const segModels = ["GBDT re-ranker (stacked)", "LSTM", "Bayesian hierarchical Markov", "Markov-1 (global)"];
  $("#txt-seg").textContent = `${pct(rv.n / (rv.n + ex.n))} of next check-ins are places the person has been before. There the re-ranker is right first time ${pct(rv["GBDT re-ranker (stacked)"])} of the time; for a place they have never visited, ${pct(ex["GBDT re-ranker (stacked)"])}.`;
  $("#chart-seg").innerHTML = groupBars([["Revisit", rv], ["New place", ex]], segModels);
  // ablation
  const A = R.ablation, full = A[0];
  const drop = A.slice(1).map(a => ({ name: a.variant.replace("without ", ""), d: full.MRR - a.MRR })).sort((a, b) => b.d - a.d);
  const NAMES = { user: "user history features", lstm: "LSTM features", bayes_markov: "Bayesian and Markov scores", venue_context: "venue, distance and time" };
  $("#txt-abl").textContent = `Removing ${NAMES[drop[0].name]} costs the most: MRR falls by ${drop[0].d.toFixed(3)}. Each bar is the MRR lost when one feature group is left out.`;
  const mx = Math.max(...drop.map(x => x.d), 1e-3);
  let ga = "";
  drop.forEach((x, i) => { const y = 6 + i * 34;
    ga += `<text x="0" y="${y + 12}">${NAMES[x.name]}</text><rect x="0" y="${y + 17}" width="${Math.max(2, 230 * Math.max(x.d, 0) / mx)}" height="10" rx="2" fill="${col("--l-hybrid")}"><title>MRR −${x.d.toFixed(4)}</title></rect><text class="muted" x="${Math.max(2, 230 * x.d / mx) + 6}" y="${y + 26}">${x.d >= 0 ? "−" : "+"}${Math.abs(x.d).toFixed(Math.abs(x.d) < 0.001 ? 4 : 3)}</text>`; });
  $("#chart-abl").innerHTML = svgEl(300, drop.length * 34 + 10, ga, "MRR lost per removed feature group");
  // by hour
  // hours with too few test predictions would give meaningless 0% / 100% points, so leave them out
  const MIN_N = 25, HN = R.by_hour_n;
  const HR = R.by_hour, allKeys = Object.keys(HR["GBDT re-ranker (stacked)"]).map(Number).sort((a, b) => a - b);
  const keys = HN ? allKeys.filter(k => (HN[k] || 0) >= MIN_N) : allKeys;
  const vals = HR["GBDT re-ranker (stacked)"];
  const lo = keys.reduce((a, k) => vals[k] < vals[a] ? k : a, keys[0]), hi = keys.reduce((a, k) => vals[k] > vals[a] ? k : a, keys[0]);
  $("#txt-hour").textContent = `Accuracy@1 of the re-ranker by hour of the next check-in: best around ${fmtH(hi)} (${pct(vals[hi])}), worst around ${fmtH(lo)} (${pct(vals[lo])}), when people have the most choices.${keys.length < allKeys.length ? ` Hours with fewer than ${MIN_N} test predictions are left out.` : ""}`;
  $("#chart-hour").innerHTML = lineChart(HR, keys, segModels);
}

function groupBars(groups, models) {
  const W = 300, H = 170, bw = 26, gap = 30;
  let g = `<line class="grid" x1="0" x2="${W}" y1="140" y2="140"/>`;
  groups.forEach(([label, seg], gi) => {
    const x0 = 10 + gi * (models.length * bw + gap);
    models.forEach((m, i) => { const v = seg[m], h = 120 * v;
      g += `<rect x="${x0 + i * bw}" y="${140 - h}" width="${bw - 4}" height="${h}" rx="2" fill="${col(FAMILY(m))}"><title>${esc(m)}: ${pct(v)}</title></rect>`;
      if (i === 0) g += `<text x="${x0 + i * bw + (bw - 4) / 2}" y="${134 - h}" text-anchor="middle" font-weight="700">${pct(v)}</text>`; });
    g += `<text class="muted" x="${x0}" y="158">${label}</text>`;
  });
  return svgEl(W, H, g, "Accuracy@1 for revisits and new places") + legend(models);
}
function lineChart(HR, keys, models) {
  const W = 300, H = 160, x = k => 20 + (k / 22) * 270, y = v => 140 - v * 130;
  let g = `<line class="grid" x1="20" x2="290" y1="140" y2="140"/>`;
  [0, 6, 12, 18].forEach(k => g += `<text class="muted" x="${x(k)}" y="156" text-anchor="middle">${fmtH(k)}</text>`);
  models.forEach(m => { const pts = keys.map(k => `${x(k)},${y(HR[m][k])}`).join(" ");
    g += `<polyline points="${pts}" fill="none" stroke="${col(FAMILY(m))}" stroke-width="${m.startsWith("GBDT") ? 3 : 2}"><title>${esc(m)}</title></polyline>`; });
  return svgEl(W, H, g, "Accuracy@1 by hour of day") + legend(models);
}
const legend = models => `<p class="sub" style="font-size:13px;color:var(--ink-3);display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 0">` +
  models.map(m => `<span><span class="sw" style="display:inline-block;width:9px;height:9px;border-radius:50%;background:${col(FAMILY(m))};margin-right:5px"></span>${esc(m.replace(" (stacked)", "").replace("Bayesian hierarchical Markov", "Bayesian"))}</span>`).join("") + "</p>";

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
  const RK = { gbdt: ["Re-ranker", "--l-hybrid"], lstm: ["LSTM", "--l-neural"], bayes: ["Bayesian", "--l-bayes"], markov: ["Markov", "--l-markov"] };
  $("#replay-steps").innerHTML = t.steps.map((s, i) => {
    const hit = s.rank.gbdt <= 1, top5 = s.rank.gbdt <= 5;
    return `<li><div class="hd"><span>${i + 1} → ${i + 2}: <b>${esc(V.name[s.frm])}</b> to <b>${esc(V.name[s.to])}</b> at ${fmtH(s.hour)}</span>
      <span class="${top5 ? "hit" : "miss"}">${hit ? "Right first time" : top5 ? `In the top 5 (rank ${Math.round(s.rank.gbdt)})` : `Missed (rank ${Math.round(s.rank.gbdt)})`}</span></div>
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
