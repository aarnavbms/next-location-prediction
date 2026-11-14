import { CityModel } from "./models.js";

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const CSS = getComputedStyle(document.documentElement);
const col = n => CSS.getPropertyValue(n).trim();
const MODEL_COLOR = { ensemble: "--l-hybrid", lstm: "--l-neural", bayes: "--l-bayes", markov: "--l-markov" };
const MODEL_NOTE = {
  ensemble: "LSTM and Bayesian probabilities combined. The strongest model that runs in the browser.",
  lstm: "Reads the trip as a sequence. Its copy gate decides whether you return somewhere you've been or explore.",
  bayes: "Crowd transitions from your last stop, smoothed by time-of-day popularity and by the places in your trip.",
  markov: "Only looks at where people went next from your last stop. The classic baseline.",
};
const REF_DAY = { 0: Date.UTC(2012, 10, 14), 1: Date.UTC(2012, 10, 17) };   // a Wednesday and a Saturday

const state = { city: "NYC", models: {}, trip: [], model: "ensemble", start: 10, weekend: 0, gap: 1, preds: [] };

// ======================================================================= map (canvas, web mercator)
class Map {
  constructor(canvas) {
    this.cv = canvas; this.ctx = canvas.getContext("2d");
    this.z = 12; this.cx = 0; this.cy = 0;           // centre in world pixels at zoom z
    this.tiles = new globalThis.Map(); this.tileFail = 0;
    this.hover = -1; this.data = null;
    this.resize(); new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.bindEvents();
  }
  world(lat, lon, z = this.z) {
    const s = 256 * 2 ** z, r = Math.PI / 180;
    return [(lon + 180) / 360 * s, (1 - Math.log(Math.tan(lat * r) + 1 / Math.cos(lat * r)) / Math.PI) / 2 * s];
  }
  toScreen(lat, lon) { const [x, y] = this.world(lat, lon); return [x - this.cx + this.w / 2, y - this.cy + this.h / 2]; }
  fit(b) {
    const [s, w, n, e] = b;
    for (let z = 15; z >= 8; z--) {
      const [x1, y1] = this.world(n, w, z), [x2, y2] = this.world(s, e, z);
      if (x2 - x1 < this.w * 0.95 && y2 - y1 < this.h * 0.95) { this.z = z; this.cx = (x1 + x2) / 2; this.cy = (y1 + y2) / 2; break; }
    }
    this.draw();
  }
  zoomAt(f, px = this.w / 2, py = this.h / 2) {
    const nz = Math.min(17, Math.max(8, this.z + f));
    const k = 2 ** (nz - this.z);
    const wx = this.cx + px - this.w / 2, wy = this.cy + py - this.h / 2;
    this.cx = wx * k - (px - this.w / 2); this.cy = wy * k - (py - this.h / 2); this.z = nz;
    this.draw();
  }
  resize() {
    const r = this.cv.getBoundingClientRect(), d = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height; this.cv.width = r.width * d; this.cv.height = r.height * d;
    this.ctx.setTransform(d, 0, 0, d, 0, 0); this.draw();
  }
  tile(z, x, y) {
    const key = `${z}/${x}/${y}`;
    if (this.tiles.has(key)) return this.tiles.get(key);
    const img = new Image(); img.crossOrigin = "anonymous";
    img.onload = () => this.draw(); img.onerror = () => { this.tileFail++; img.failed = true; };
    img.src = `https://${"abcd"[(x + y) % 4]}.basemaps.cartocdn.com/light_all/${z}/${x}/${y}${devicePixelRatio > 1 ? "@2x" : ""}.png`;
    this.tiles.set(key, img); return img;
  }
  draw() {
    if (!this.w) return;
    const c = this.ctx, zi = Math.floor(this.z), sc = 2 ** (this.z - zi), ts = 256 * sc;
    c.fillStyle = "#e9edf1"; c.fillRect(0, 0, this.w, this.h);
    const ox = this.cx - this.w / 2, oy = this.cy - this.h / 2;
    const x0 = Math.floor(ox / ts), y0 = Math.floor(oy / ts), n = 2 ** zi;
    for (let x = x0; x * ts < ox + this.w; x++) for (let y = y0; y * ts < oy + this.h; y++) {
      if (y < 0 || y >= n) continue;
      const img = this.tile(zi, ((x % n) + n) % n, y);
      if (img.complete && !img.failed && img.naturalWidth) c.drawImage(img, x * ts - ox, y * ts - oy, ts + 0.5, ts + 0.5);
    }
    if (this.data) this.drawData();
  }
  drawData() {
    const c = this.ctx, d = this.data, V = d.venues, zf = Math.max(0, this.z - 11);
    const pts = this.pts = [];
    c.globalAlpha = 0.55; c.fillStyle = col("--ink-3");
    for (let v = 0; v < V.n.length; v++) {
      if (V.lat[v] === null) continue;
      const [x, y] = this.toScreen(V.lat[v], V.lon[v]);
      if (x < -10 || y < -10 || x > this.w + 10 || y > this.h + 10) continue;
      const r = Math.min(7, 1.2 + Math.sqrt(V.n[v]) * 0.05 * (1 + zf * 0.6));
      c.beginPath(); c.arc(x, y, r, 0, 7); c.fill(); pts.push([x, y, v]);
    }
    c.globalAlpha = 1;
    // landmarks
    c.font = "600 12px Archivo, sans-serif"; c.textBaseline = "middle";
    const boxes = [];                                    // landmarks are sorted by popularity: busiest label wins
    for (const lm of d.meta.landmarks) {
      const [x, y] = this.toScreen(V.lat[lm.v], V.lon[lm.v]);
      if (x < 0 || y < 0 || x > this.w || y > this.h) continue;
      c.fillStyle = "#fff"; c.strokeStyle = col("--ink"); c.lineWidth = 2;
      c.beginPath(); c.arc(x, y, 5, 0, 7); c.fill(); c.stroke();
      const bw = c.measureText(lm.name).width, box = [x + 7, y - 8, x + 11 + bw, y + 8];
      if (boxes.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) continue;
      boxes.push(box);
      c.lineWidth = 3; c.strokeStyle = "rgba(255,255,255,.9)"; c.strokeText(lm.name, x + 9, y); c.fillStyle = col("--ink"); c.fillText(lm.name, x + 9, y);
    }
    // prediction branches
    const trip = state.trip, last = trip[trip.length - 1];
    const mc = col(MODEL_COLOR[state.model]);
    if (last) {
      const [lx, ly] = this.toScreen(V.lat[last.v], V.lon[last.v]);
      state.preds.slice().reverse().forEach((p, ri) => {
        const i = state.preds.length - 1 - ri;
        if (V.lat[p.v] === null) return;
        const [x, y] = this.toScreen(V.lat[p.v], V.lon[p.v]);
        c.setLineDash([6, 5]); c.strokeStyle = mc; c.lineWidth = i < 3 ? 3 : 1.5; c.globalAlpha = i < 3 ? .9 : .5;
        c.beginPath(); c.moveTo(lx, ly); c.lineTo(x, y); c.stroke(); c.setLineDash([]); c.globalAlpha = 1;
        c.fillStyle = mc; c.beginPath(); c.arc(x, y, 11, 0, 7); c.fill();
        c.fillStyle = "#fff"; c.font = "700 12px Archivo, sans-serif"; c.textAlign = "center"; c.fillText(i + 1, x, y + 0.5); c.textAlign = "left";
      });
    }
    // the trip as a transit line
    if (trip.length) {
      c.strokeStyle = col("--trip"); c.lineWidth = 7; c.lineJoin = c.lineCap = "round";
      c.beginPath(); trip.forEach((s, i) => { const [x, y] = this.toScreen(V.lat[s.v], V.lon[s.v]); i ? c.lineTo(x, y) : c.moveTo(x, y); }); c.stroke();
      trip.forEach(s => { const [x, y] = this.toScreen(V.lat[s.v], V.lon[s.v]);
        c.fillStyle = "#fff"; c.strokeStyle = col("--trip"); c.lineWidth = 4; c.beginPath(); c.arc(x, y, 8, 0, 7); c.fill(); c.stroke(); });
    }
    if (this.hover >= 0 && V.lat[this.hover] !== null) {
      const [x, y] = this.toScreen(V.lat[this.hover], V.lon[this.hover]);
      c.strokeStyle = col("--ink"); c.lineWidth = 2; c.beginPath(); c.arc(x, y, 9, 0, 7); c.stroke();
    }
  }
  nearest(px, py) {
    let best = -1, bd = 14 * 14;
    for (const [x, y, v] of this.pts || []) { const d = (x - px) ** 2 + (y - py) ** 2; if (d < bd) { bd = d; best = v; } }
    return best;
  }
  bindEvents() {
    const cv = this.cv; const ptrs = new globalThis.Map(); let moved = false, pinch = null;
    cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.offsetX, e.offsetY]); moved = false; });
    cv.addEventListener("pointermove", e => {
      if (ptrs.has(e.pointerId)) {
        const [px, py] = ptrs.get(e.pointerId);
        if (ptrs.size === 2) {
          const [a, b] = [...ptrs.values()]; const d0 = Math.hypot(a[0] - b[0], a[1] - b[1]);
          ptrs.set(e.pointerId, [e.offsetX, e.offsetY]);
          const [a2, b2] = [...ptrs.values()]; const d1 = Math.hypot(a2[0] - b2[0], a2[1] - b2[1]);
          if (d0 > 0) this.zoomAt(Math.log2(d1 / d0), (a2[0] + b2[0]) / 2, (a2[1] + b2[1]) / 2);
          moved = true; return;
        }
        const dx = e.offsetX - px, dy = e.offsetY - py;
        if (Math.abs(dx) + Math.abs(dy) > 2) { moved = true; cv.classList.add("dragging"); }
        this.cx -= dx; this.cy -= dy; ptrs.set(e.pointerId, [e.offsetX, e.offsetY]); this.draw(); return;
      }
      const v = this.nearest(e.offsetX, e.offsetY);
      if (v !== this.hover) { this.hover = v; this.draw(); }
      const tip = $("#tip");
      if (v >= 0) {
        const V = this.data.venues;
        tip.innerHTML = `<b>${esc(V.name[v])}</b>${esc(this.data.meta.categories[V.cat[v]])}, ${V.n[v].toLocaleString()} check-ins`;
        tip.style.left = e.offsetX + "px"; tip.style.top = e.offsetY + "px"; tip.hidden = false;
      } else tip.hidden = true;
    });
    const up = e => {
      ptrs.delete(e.pointerId); cv.classList.remove("dragging");
      if (!moved && e.type === "pointerup") { const v = this.nearest(e.offsetX, e.offsetY); if (v >= 0) addStop(v); }
    };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("pointerleave", () => { $("#tip").hidden = true; if (this.hover >= 0) { this.hover = -1; this.draw(); } });
    cv.addEventListener("wheel", e => { e.preventDefault(); this.zoomAt(-Math.sign(e.deltaY) * 0.5, e.offsetX, e.offsetY); }, { passive: false });
    cv.addEventListener("keydown", e => {
      const step = 80;
      if (e.key === "+" || e.key === "=") this.zoomAt(0.5); else if (e.key === "-") this.zoomAt(-0.5);
      else if (e.key.startsWith("Arrow")) { e.preventDefault(); this.cx += { ArrowLeft: -step, ArrowRight: step }[e.key] || 0; this.cy += { ArrowUp: -step, ArrowDown: step }[e.key] || 0; this.draw(); }
    });
    $("#zin").onclick = () => this.zoomAt(1); $("#zout").onclick = () => this.zoomAt(-1);
  }
}

const esc = s => String(s).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const fmtH = h => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`;

// ======================================================================= demo logic
const map = new Map($("#map"));

async function loadCity(city) {
  state.city = city;
  $$("[data-city]").forEach(b => b.setAttribute("aria-checked", b.dataset.city === city));
  $("#loading").hidden = false;
  if (!state.models[city]) state.models[city] = await CityModel.load(`data/${city}`);
  const m = state.models[city];
  map.data = m; map.hover = -1;
  $("#loading").hidden = true;
  state.trip = []; state.preds = [];
  $("#chips").innerHTML = m.meta.landmarks.slice(0, 10).map(l => `<button type="button" data-v="${l.v}">${esc(l.name)}</button>`).join("");
  $$("#chips button").forEach(b => b.onclick = () => addStop(+b.dataset.v, true));
  map.fit(m.meta.bounds);
  update();
}

function stopTime(i) { return state.start + i * state.gap; }
function toT(h) { return REF_DAY[state.weekend] / 1000 + Math.round(h * 3600); }

function addStop(v, center = false) {
  const m = state.models[state.city];
  if (m.private[v]) return;
  state.trip.push({ v });
  if (center) {
    map.z = Math.max(map.z, 13);
    [map.cx, map.cy] = map.world(m.venues.lat[v], m.venues.lon[v]);
  }
  update();
}

function update() {
  const m = state.models[state.city];
  if (!m) return;
  const V = m.venues;
  const trip = state.trip.map((s, i) => ({ v: s.v, t: toT(stopTime(i)) }));
  $("#trip").innerHTML = state.trip.map((s, i) => `<li><span class="stop-name">${esc(V.name[s.v])}</span>
    <span class="stop-meta">${fmtH(stopTime(i) % 24)}, ${esc(m.meta.categories[V.cat[s.v]])}</span>
    <button class="rm" type="button" data-i="${i}" aria-label="Remove ${esc(V.name[s.v])}">×</button></li>`).join("");
  $$("#trip .rm").forEach(b => b.onclick = () => { state.trip.splice(+b.dataset.i, 1); update(); });
  $("#trip-empty").hidden = state.trip.length > 0;
  $("#model-note").textContent = MODEL_NOTE[state.model];
  const preds = $("#preds");
  preds.style.setProperty("--c", col(MODEL_COLOR[state.model]));
  if (!trip.length) { state.preds = []; preds.innerHTML = ""; map.draw(); return; }
  const th = stopTime(trip.length);
  const target = { t: toT(th), hour: Math.floor(th) % 24, weekend: state.weekend };
  const t0 = performance.now();
  state.preds = m.predict(state.model, trip, target, 10);
  const ms = performance.now() - t0;
  const d = m.distFrom(trip[trip.length - 1].v);
  const max = state.preds[0]?.p || 1;
  preds.innerHTML = state.preds.map((p, i) => `<li tabindex="0" data-v="${p.v}">
      <span class="n">${i + 1}</span><span class="nm">${p.v === trip[trip.length - 1].v ? "Stay at " : ""}${esc(V.name[p.v])}</span><span class="pc">${(p.p * 100).toFixed(1)}%</span>
      <span class="sub">${esc(m.meta.categories[V.cat[p.v]])}${p.v === trip[trip.length - 1].v ? ", a new check-in at the same place" : `, ${d[p.v] < 1 ? Math.round(d[p.v] * 1000) + " m" : d[p.v].toFixed(1) + " km"} away`}</span>
      <span class="bar" style="width:${Math.max(4, 100 * p.p / max)}%"></span></li>`).join("")
    + `<li class="sub" style="cursor:default;border:0;display:block">Predicted for ${fmtH(th % 24)} in ${ms.toFixed(0)} ms. Click a place to go there.</li>`;
  $$("#preds li[data-v]").forEach(li => { li.onclick = () => addStop(+li.dataset.v); li.onkeydown = e => { if (e.key === "Enter") addStop(+li.dataset.v); }; });
  map.draw();
}

$$("[data-city]").forEach(b => b.onclick = () => loadCity(b.dataset.city));
$$("[data-model]").forEach(b => b.onclick = () => {
  state.model = b.dataset.model; $$("[data-model]").forEach(x => x.setAttribute("aria-selected", x === b)); update();
});
$("#start-hour").innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}" ${h === 10 ? "selected" : ""}>${fmtH(h)}</option>`).join("");
$("#start-hour").onchange = e => { state.start = +e.target.value; update(); };
$("#daytype").onchange = e => { state.weekend = +e.target.value; update(); };
$("#gap").onchange = e => { state.gap = +e.target.value; update(); };
$("#clear").onclick = () => { state.trip = []; update(); };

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
    ${pct(mk["Acc@1"])} and popularity alone ${pct(pop["Acc@1"])}. Predicting just the category of the next place, it is right ${pct(cat["Acc@1"])} of the time.`;
  // bar chart: Acc@1 solid, Acc@10 light
  const W = 980, left = 230, bw = 640, rh = 28, top = 10, H = top + rows.length * rh + 30;
  const x = v => left + v * bw;
  let g = "";
  [0, .25, .5, .75, 1].forEach(t => g += `<line class="grid" x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${top + rows.length * rh}"/><text class="muted" x="${x(t)}" y="${H - 8}" text-anchor="middle">${t * 100}%</text>`);
  rows.forEach((r, i) => {
    const y = top + i * rh, c = col(FAMILY(r.model));
    g += `<text x="${left - 10}" y="${y + 17}" text-anchor="end" font-weight="${i === 0 ? 700 : 400}">${esc(r.model)}</text>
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
  const HR = R.by_hour, keys = Object.keys(HR["GBDT re-ranker (stacked)"]).map(Number).sort((a, b) => a - b);
  const vals = HR["GBDT re-ranker (stacked)"];
  const lo = keys.reduce((a, k) => vals[k] < vals[a] ? k : a, keys[0]), hi = keys.reduce((a, k) => vals[k] > vals[a] ? k : a, keys[0]);
  $("#txt-hour").textContent = `Accuracy@1 of the re-ranker by hour of the next check-in: best around ${fmtH(hi)} (${pct(vals[hi])}), worst around ${fmtH(lo)} (${pct(vals[lo])}), when people have the most choices.`;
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

$$("[data-rcity]").forEach(b => b.onclick = () => { renderResults(b.dataset.rcity); renderReplay(b.dataset.rcity); });

// ======================================================================= replay
const REPLAY = {};
async function renderReplay(city, idx = 0) {
  if (!REPLAY[city]) REPLAY[city] = await fetch(`data/${city}/replay.json`).then(r => r.json());
  const m = state.models[city] || (state.models[city] = await CityModel.load(`data/${city}`));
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
  let g = `<polyline points="${stops.map(v => P(v).join(",")).join(" ")}" fill="none" stroke="${col("--trip")}" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>`;
  stops.forEach((v, i) => { const [x, y] = P(v); g += `<circle cx="${x}" cy="${y}" r="8" fill="#fff" stroke="${col("--trip")}" stroke-width="4"><title>${esc(V.name[v])}</title></circle><text x="${x + 11}" y="${y + 4}">${i + 1}</text>`; });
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
  const startCity = location.hash === "#tokyo" ? "TKY" : "NYC";
  await loadCity(startCity);
  RESULTS = await fetch("data/results.json").then(r => r.json());
  const n = Object.values(RESULTS.cities).reduce((a, c) => a + c.dataset.checkins, 0);
  $("#n-checkins").textContent = n.toLocaleString();
  renderResults(startCity);
  renderReplay(startCity);
  // start with a demo trip so the first view already shows predictions
  const m = state.models[startCity];
  const first = m.meta.landmarks.find(l => l.name === (startCity === "TKY" ? "Shinjuku Station" : "Times Square"));
  if (first && !state.trip.length) addStop(first.v, true);
})();
