// Next Stop: map app. Canvas web-mercator map, category-coloured places, trip route and predicted-stop pins.
import { CityModel } from "./models.js?v=9fc84d2";
import { placeMedia } from "./photos.js?v=9fc84d2";

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
const fmtH = h => { h = ((h % 24) + 24) % 24; return `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.round((h % 1) * 60)).padStart(2, "0")}`; };
const fmtD = km => km < 1 ? `${Math.round(km * 100) * 10} m` : `${km.toFixed(km < 10 ? 1 : 0)} km`;
const fmtN = n => n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

// ============================================================ place categories → icon + colour
const ICON = {
  food: "M7 2h1.5v6h1V2H11v6h1V2h1.5v8a2.5 2.5 0 0 1-2 2.45V22h-2v-9.55A2.5 2.5 0 0 1 7 10zM17.5 2C19 2 20 4.5 20 8v5h-2v9h-2V2z",
  cafe: "M4 7h13v5a6 6 0 0 1-6 6h-1a6 6 0 0 1-6-6zm13 1h1.5a3 3 0 0 1 0 6H17v-2h1.5a1 1 0 0 0 0-2H17zM3 20h15v2H3z",
  bar: "M4 3h16l-7 8.5V18h4v2H7v-2h4v-6.5zm4.3 2 3.7 4.5L15.7 5z",
  shop: "M5 7h14l1 15H4zm4 0a3 3 0 0 1 6 0h-2a1 1 0 0 0-2 0zm0 3v2h2v-2zm4 0v2h2v-2z",
  transit: "M7 2h10a3 3 0 0 1 3 3v10a3 3 0 0 1-2.4 2.94L19.5 21h-2.4l-1.7-3H8.6l-1.7 3H4.5l1.9-3.06A3 3 0 0 1 4 15V5a3 3 0 0 1 3-3zM6 5v5h12V5zm1.5 7.5v2h2v-2zm7 0v2h2v-2z",
  park: "M12 2l5.5 8H15l4 6h-6v6h-2v-6H5l4-6H6.5z",
  gym: "M1 10h2V8h3v8H3v-2H1zm22 0h-2V8h-3v8h3v-2h2zM7 6h3v12H7zm7 0h3v12h-3zm-4 5h4v2h-4z",
  edu: "M12 3 1 9l11 6 9-4.9V17h2V9zM5 13.2v4L12 21l7-3.8v-4L12 17z",
  work: "M9 3h6a2 2 0 0 1 2 2v2h3a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V9a2 2 0 0 1 2-2h3V5a2 2 0 0 1 2-2zm0 2v2h6V5z",
  home: "M12 3l9 8h-3v9h-4.5v-6h-3v6H6v-9H3z",
  health: "M9.5 3h5v6.5H21v5h-6.5V21h-5v-6.5H3v-5h6.5z",
  sights: "M12 2l10 5v2H2V7zM4 10h3v8H4zm6.5 0h3v8h-3zM17 10h3v8h-3zM2 19h20v3H2z",
  fun: "M12 2l2.9 6.6 7.1.6-5.4 4.7 1.6 7.1L12 17.3 5.8 21l1.6-7.1L2 9.2l7.1-.6z",
  hotel: "M2 5h2v8h18v7h-2v-3H4v3H2zm4 3.5a2 2 0 1 1 4 0 2 2 0 0 1-4 0zM11 7h7a4 4 0 0 1 4 4v1H11z",
  other: "M12 2a7 7 0 0 1 7 7c0 5.2-7 13-7 13S5 14.2 5 9a7 7 0 0 1 7-7zm0 4.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z",
};
// order matters: first match wins
const GROUPS = [
  ["transit", "Transit", "#4A6E9A", /Station|Subway|Bus|Airport|Train|Rail|Ferry|Road|Bridge|Taxi|Platform|Travel|Highway|Parking|Gas|Boat/],
  ["cafe", "Coffee", "#8C5A3C", /Coffee|Café|Cafe|Tea|Bakery|Donut|Dessert|Ice Cream|Bagel|Cupcake|Juice/],
  ["bar", "Bars", "#7D4E7A", /\bBar\b|Bar$|Pub|Brewery|Beer|Wine|Nightlife|Lounge|Nightclub|Sake|Karaoke|Speakeasy/],
  ["hotel", "Hotels", "#B0607E", /Hotel|Hostel|Motel|Bed & Breakfast/],
  ["home", "Homes", "#A69B86", /Home|Residential|Apartment|Housing|Neighborhood|\bCity\b|Town|Village/],
  ["shop", "Shopping", "#3F8A8C", /Store|Shop|Mall|Market|Boutique|Convenience|Pharmacy|Drugstore|Salon|Barbershop|Arcade$/],
  ["food", "Food", "#B5613A", /Restaurant|Food|Joint|Place|Pizza|Diner|Deli|Ramen|Noodle|Sushi|Steak|Burger|Snack|Dumpling|Bistro|Taco|Burrito|Breakfast|Cafeteria|Gastropub|Udon|Soba|Tempura|Yakitori|BBQ|Fried/],
  ["gym", "Fitness", "#5F8F7A", /Gym|Fitness|Yoga|Pool|Sports|Athletic|Tennis|Golf|Martial|Track|Climbing/],
  ["edu", "Schools", "#6B5B95", /College|University|School|Library|Academic|Student/],
  ["health", "Health", "#B85050", /Medical|Hospital|Doctor|Dentist|Clinic|Health|Spa|Emergency/],
  ["park", "Parks", "#7A9E82", /Park|Outdoors|Garden|Beach|Plaza|River|Lake|Scenic|Trail|Playground|Field|Harbor|Mountain|Pier|Bay/],
  ["sights", "Sights", "#C9962A", /Shrine|Temple|Church|Museum|Historic|Monument|Landmark|Art|Gallery|Castle|Mosque|Spiritual|Tower|Zoo|Aquarium|Synagogue|Cemetery/],
  ["fun", "Fun", "#A8507A", /Theater|Cinema|Movie|Music|Concert|Stadium|Arena|Arcade|Entertainment|Event|Hall|Bowling|Casino|Comedy|Pool Hall|Game/],
  ["work", "Work", "#8C7B62", /Office|Building|Government|Bank|Conference|Convention|Post Office|Factory|Tech|Startup|Coworking|Court/],
];
const GROUP_INFO = Object.fromEntries([...GROUPS.map(g => [g[0], { label: g[1], color: g[2] }]), ["other", { label: "Other", color: "#A69B86" }]]);
const groupOf = cat => (GROUPS.find(g => g[3].test(cat)) || ["other"])[0];
const PATH = Object.fromEntries(Object.entries(ICON).map(([k, d]) => [k, new Path2D(d)]));
const iconSvg = (g, cls = "") => `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true" style="--c:${GROUP_INFO[g].color}"><path d="${ICON[g]}"/></svg>`;
const FILTER_CHIPS = ["food", "cafe", "bar", "transit", "shop", "park", "sights", "fun"];

const MODEL_NOTE = {
  ensemble: "LSTM and Bayesian combined. The most accurate model that runs in your browser.",
  lstm: "A neural network that reads your trip in order and learns when people return to a place versus explore.",
  bayes: "Where the crowd goes next from your last stop, adjusted for time of day and the places in your trip.",
  markov: "Only counts where people went next from your last stop. The simplest baseline.",
};
const REF_DAY = { 0: Date.UTC(2012, 10, 14), 1: Date.UTC(2012, 10, 17) };   // a Wednesday and a Saturday in the data period
const START = { NYC: "Times Square", TKY: "Shinjuku Station", BLR: "MG Road" };
const HASH = { NYC: "", TKY: "#tokyo", BLR: "#bangalore" };
let CITY_LIST = [{ code: "NYC", name: "New York" }, { code: "TKY", name: "Tokyo" }];
const cityName = c => (CITY_LIST.find(x => x.code === c) || {}).name || c;

const state = { city: "NYC", models: {}, trip: [], model: "ensemble", start: 10, weekend: 0, gap: 1, preds: [], filter: null,
  selected: -1, hl: -1 };

// ============================================================ map
// Street tiles that need no API key. If the first provider fails to load, the map switches to the next one.
const TILES = [
  { url: (z, x, y) => `https://tile.openstreetmap.org/${z}/${x}/${y}.png`,
    attrib: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' },
  { url: (z, x, y) => `https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/${z}/${y}/${x}`,
    attrib: 'Tiles © <a href="https://www.esri.com">Esri</a> · © <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors' },
];
class MapView {
  constructor(canvas) {
    this.cv = canvas; this.ctx = canvas.getContext("2d");
    this.z = 12; this.cx = 0; this.cy = 0;                 // centre in world pixels at zoom z
    this.tiles = new Map(); this.okBy = {}; this.failBy = {}; this.hover = -1; this.city = null; this.raf = 0;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize(); this.bind();
  }
  // world pixel coords at zoom z from unit mercator coords
  scale(z = this.z) { return 256 * 2 ** z; }
  unit(lat, lon) { const r = Math.PI / 180; return [(lon + 180) / 360, (1 - Math.log(Math.tan(lat * r) + 1 / Math.cos(lat * r)) / Math.PI) / 2]; }
  screenOfUnit(ux, uy) { const s = this.scale(); return [ux * s - this.cx + this.w / 2, uy * s - this.cy + this.h / 2]; }
  screenOf(v) { const c = this.city; return this.screenOfUnit(c.ux[v], c.uy[v]); }
  // the panel covers the left of the map on desktop; keep content centred in the visible part
  inset() { return innerWidth > 760 ? { l: 420, b: 80, t: 70 } : { l: 0, b: innerHeight * 0.46, t: 108 }; }
  setCity(c) { this.city = c; this.hover = -1; }
  fitUnits(pts, maxZ = 15) {
    const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const ins = this.inset(), W = this.w - ins.l - 80, H = this.h - ins.b - ins.t - 70;
    let z = maxZ;
    while (z > 9 && ((x1 - x0) * this.scale(z) > W || (y1 - y0) * this.scale(z) > H)) z -= 0.25;
    const s = this.scale(z);
    return { z, cx: (x0 + x1) / 2 * s - ins.l / 2, cy: (y0 + y1) / 2 * s + (ins.b - ins.t) / 2 - 15 };
  }
  flyTo(t, ms = 450) {
    if (reduceMotion || ms === 0) { Object.assign(this, t); this.draw(); return; }
    const a = { z: this.z, ux: this.cx / this.scale(), uy: this.cy / this.scale() };
    const b = { z: t.z, ux: t.cx / this.scale(t.z), uy: t.cy / this.scale(t.z) };
    const t0 = performance.now(), ease = x => x < .5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2;
    cancelAnimationFrame(this.anim);
    const step = now => {
      const k = ease(Math.min(1, (now - t0) / ms));
      this.z = a.z + (b.z - a.z) * k;
      const s = this.scale();
      this.cx = (a.ux + (b.ux - a.ux) * k) * s; this.cy = (a.uy + (b.uy - a.uy) * k) * s;
      this.drawNow();
      if (k < 1) this.anim = requestAnimationFrame(step);
    };
    this.anim = requestAnimationFrame(step);
  }
  centreOn(v, z = Math.max(this.z, 14)) {
    const s = this.scale(z), ins = this.inset();
    this.flyTo({ z, cx: this.city.ux[v] * s - ins.l / 2, cy: this.city.uy[v] * s + (ins.b - ins.t) / 2 - 60 });
  }
  zoomAt(dz, px = this.w / 2, py = this.h / 2) {
    const nz = Math.min(18, Math.max(9, this.z + dz)), k = 2 ** (nz - this.z);
    const wx = this.cx + px - this.w / 2, wy = this.cy + py - this.h / 2;
    this.cx = wx * k - (px - this.w / 2); this.cy = wy * k - (py - this.h / 2); this.z = nz;
    this.draw();
  }
  resize() {
    const r = this.cv.getBoundingClientRect(), d = Math.min(2, devicePixelRatio || 1);
    this.w = r.width; this.h = r.height; this.dpr = d;
    this.cv.width = Math.round(r.width * d); this.cv.height = Math.round(r.height * d);
    this.ctx.setTransform(d, 0, 0, d, 0, 0); this.drawNow();
  }
  draw() { if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.drawNow(); }); }

  // ------------------------------------------------ tiles (with parent-tile fallback while loading)
  tile(z, x, y) {
    const pv = this.provider || 0, key = `${pv}/${z}/${x}/${y}`;
    let img = this.tiles.get(key);
    if (img) { this.tiles.delete(key); this.tiles.set(key, img); return img; }   // LRU touch
    img = new Image(); img.decoding = "async";      // no crossOrigin: the canvas is never read back, so tainting is fine
    img.onload = () => { img.ok = true; this.okBy[pv] = true; this.draw(); };
    img.onerror = () => {
      img.failed = true; this.failBy[pv] = (this.failBy[pv] || 0) + 1;
      if (!this.okBy[pv] && this.failBy[pv] >= 8 && pv + 1 < TILES.length) {   // provider is down or blocked: try the next
        this.provider = pv + 1; this.tiles.clear(); $(".attrib .tiles").innerHTML = TILES[this.provider].attrib; this.draw();
      } else if (!this.okBy[pv] && this.failBy[pv] >= 8) tileWarning();
    };
    img.src = TILES[pv].url(z, x, y);
    this.tiles.set(key, img);
    if (this.tiles.size > 400) { const old = this.tiles.keys().next().value; const o = this.tiles.get(old); o.src = ""; this.tiles.delete(old); }
    return img;
  }
  peek(z, x, y) { const i = this.tiles.get(`${this.provider || 0}/${z}/${x}/${y}`); return i && i.ok ? i : null; }
  drawTiles() {
    const c = this.ctx, zi = Math.max(0, Math.round(this.z)), ts = 256 * 2 ** (this.z - zi), n = 2 ** zi;
    const ox = this.cx - this.w / 2, oy = this.cy - this.h / 2;
    for (let x = Math.floor(ox / ts); x * ts < ox + this.w; x++) for (let y = Math.floor(oy / ts); y * ts < oy + this.h; y++) {
      if (y < 0 || y >= n) continue;
      const xx = ((x % n) + n) % n, dx = x * ts - ox, dy = y * ts - oy;
      const img = this.tile(zi, xx, y);
      if (img.ok) { c.drawImage(img, dx, dy, ts + .6, ts + .6); continue; }
      // fall back to a loaded ancestor, cropped and scaled
      for (let up = 1; up <= 4; up++) {
        const p = this.peek(zi - up, xx >> up, y >> up);
        if (!p) continue;
        const f = 2 ** up, sw = p.naturalWidth / f, sx = (xx % f) * sw, sy = (y % f) * sw;
        c.drawImage(p, sx, sy, sw, sw, dx, dy, ts + .6, ts + .6); break;
      }
    }
  }

  // ------------------------------------------------ data layers
  drawNow() {
    if (!this.w) return;
    const c = this.ctx;
    c.fillStyle = "#F2ECDF"; c.fillRect(0, 0, this.w, this.h);
    c.filter = "sepia(.22) saturate(.8) brightness(1.03)"; this.drawTiles(); c.filter = "none";
    if (this.city) this.drawData();
    placePopup();
  }
  visibleCount() { const z = this.z; return z < 11.5 ? 250 : z < 12.5 ? 600 : z < 13.5 ? 1500 : z < 14.5 ? 3500 : 1e9; }
  drawData() {
    const c = this.ctx, m = this.city, V = m.venues, N = V.n.length;
    const lim = this.visibleCount(), big = this.z >= 14.5, pts = this.pts = [];
    const grid = new Map(), cell = 32;
    const free = (x, y) => {     // keeps big icons from piling up; busiest places claim space first
      const gx = Math.floor(x / cell), gy = Math.floor(y / cell);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        const o = grid.get((gx + i) * 4096 + gy + j);
        if (o && (o[0] - x) ** 2 + (o[1] - y) ** 2 < 31 * 31) return false;
      }
      grid.set(gx * 4096 + gy, [x, y]); return true;
    };
    const f = state.filter, predSet = new Set(state.preds.map(p => p.v)), tripSet = new Set(state.trip.map(s => s.v));
    // 1. places (venues are stored busiest first, so rank = index)
    for (let v = 0; v < N; v++) {
      if (m.priv[v] || predSet.has(v) || tripSet.has(v)) continue;
      const match = !f || (f.group ? m.grp[v] === f.group : V.cat[v] === f.cat);
      if (!match && v >= lim) continue;
      if (v >= lim && !f) break;
      const [x, y] = this.screenOf(v);
      if (x < -12 || y < -12 || x > this.w + 12 || y > this.h + 12) continue;
      const col = GROUP_INFO[m.grp[v]].color;
      c.globalAlpha = f && !match ? .25 : 1;
      if ((big || (f && match)) && match && free(x, y)) {
        const r = big ? 9 : 7.5;
        c.fillStyle = col; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
        c.strokeStyle = "#FDFAF5"; c.lineWidth = 1.5; c.stroke();
        c.save(); c.translate(x - r * .6, y - r * .6); c.scale(r * 1.2 / 24, r * 1.2 / 24); c.fillStyle = "#FDFAF5"; c.fill(PATH[m.grp[v]]); c.restore();
      } else {
        const r = big || f ? 3.5 : v < 60 ? 5 : v < 400 ? 4 : 3;
        c.fillStyle = col; c.beginPath(); c.arc(x, y, r, 0, 7); c.fill();
        c.strokeStyle = "rgba(253,250,245,.95)"; c.lineWidth = 1.2; c.stroke();
      }
      pts.push([x, y, v]);
    }
    c.globalAlpha = 1;
    // 2. labels: landmarks always, other busy places once zoomed in
    const SERIF = '"Playfair Display", Georgia, serif', SANS = 'Jost, system-ui, sans-serif';
    c.font = `500 13px ${SERIF}`; c.textBaseline = "middle"; c.lineJoin = "round";
    const boxes = [];
    const label = (v, x, y, dx, colr, weight = 500, fam = SERIF, ital = "") => {
      c.font = `${ital} ${weight} 13px ${fam}`;
      const nm = V.name[v], w = c.measureText(nm).width, box = [x + dx - 2, y - 9, x + dx + w + 2, y + 9];
      if (box[0] < 0 || box[2] > this.w || boxes.some(b => box[0] < b[2] && box[2] > b[0] && box[1] < b[3] && box[3] > b[1])) return;
      boxes.push(box);
      c.lineWidth = 3.5; c.strokeStyle = "rgba(253,250,245,.94)"; c.strokeText(nm, x + dx, y); c.fillStyle = colr; c.fillText(nm, x + dx, y);
    };
    // reserve space for trip + prediction pins first
    for (const s of state.trip) { const [x, y] = this.screenOf(s.v); boxes.push([x - 10, y - 10, x + 10, y + 10]); }
    for (const p of state.preds) { const [x, y] = this.screenOf(p.v); if (V.lat[p.v] !== null) boxes.push([x - 12, y - 32, x + 12, y]); }
    for (const s of state.trip) { const [x, y] = this.screenOf(s.v); label(s.v, x, y, 15, "#2C2218", 500); }
    state.preds.slice(0, 5).forEach(p => { if (V.lat[p.v] === null || tripSet.has(p.v)) return; const [x, y] = this.screenOf(p.v); label(p.v, x, y - 18, 15, "#B5613A", 400, SERIF, "italic"); });
    const lmLim = this.z < 12 ? 12 : this.z < 13 ? 25 : 1e9;
    m.meta.landmarks.slice(0, lmLim).forEach(l => { if (m.priv[l.v] || predSet.has(l.v) || tripSet.has(l.v)) return;
      const [x, y] = this.screenOf(l.v); if (x > 0 && y > 0 && x < this.w && y < this.h) label(l.v, x, y, big ? 13 : 8, "#5a4a38", 500); });
    if (this.z >= 15) {
      let k = 0;
      for (const [x, y, v] of pts) { if (V.landmark[v]) continue; label(v, x, y, 13, "#8C7B62", 400, SANS); if (++k > 60) break; }
    }
    // 3. trip route (white casing + blue line, like a directions route)
    const trip = state.trip;
    if (trip.length > 1) {
      const path = () => { c.beginPath(); trip.forEach((s, i) => { const [x, y] = this.screenOf(s.v); i ? c.lineTo(x, y) : c.moveTo(x, y); }); };
      c.lineCap = c.lineJoin = "round";
      path(); c.strokeStyle = "rgba(181,97,58,.14)"; c.lineWidth = 14; c.stroke();
      path(); c.strokeStyle = "#FDFAF5"; c.lineWidth = 8; c.stroke();
      path(); c.strokeStyle = "#B5613A"; c.lineWidth = 3.5; c.stroke();
    }
    // 4. dashed lines from the last stop to the top predictions
    const last = trip[trip.length - 1];
    if (last) {
      const [lx, ly] = this.screenOf(last.v);
      c.setLineDash([2, 8]); c.lineCap = "round"; c.lineDashOffset = state.hl >= 0 && !reduceMotion ? -performance.now() / 35 : 0;
      state.preds.slice(0, 5).forEach((p, i) => {
        if (p.v === last.v || V.lat[p.v] === null) return;
        const [x, y] = this.screenOf(p.v);
        c.strokeStyle = i === state.hl ? "#C9962A" : state.hl >= 0 ? "rgba(201,150,42,.2)" : "rgba(201,150,42,.6)"; c.lineWidth = i === state.hl ? 4 : 3;
        c.beginPath(); c.moveTo(lx, ly); c.lineTo(x, y); c.stroke();
      });
      c.setLineDash([]); c.lineDashOffset = 0;
      if (state.hl >= 0 && !reduceMotion) this.draw();       // keep the dashes marching while a row is hovered
    }
    // 5. trip stops
    trip.forEach((s, i) => {
      const [x, y] = this.screenOf(s.v), lastStop = i === trip.length - 1;
      if (lastStop && this.pulseUntil > performance.now()) {      // short pulse after a stop is added
        const k = 1 - (this.pulseUntil - performance.now()) / 1400;
        c.strokeStyle = `rgba(201,150,42,${(1 - k) * .8})`; c.lineWidth = 3; c.beginPath(); c.arc(x, y, 10 + k * 40, 0, 7); c.stroke(); this.draw();
      }
      c.fillStyle = lastStop ? "#2C2218" : "#FDFAF5"; c.strokeStyle = "#B5613A"; c.lineWidth = 2;
      c.beginPath(); c.arc(x, y, lastStop ? 12 : 10, 0, 7); c.fill(); c.stroke();
      c.fillStyle = lastStop ? "#E8D090" : "#B5613A"; c.font = 'italic 500 12px "Playfair Display", Georgia, serif'; c.textAlign = "center"; c.textBaseline = "middle";
      c.fillText(i + 1, x, y + .5); c.textAlign = "left";
    });
    // 6. prediction pins, drawn back to front so #1 is on top
    for (let i = state.preds.length - 1; i >= 0; i--) {
      const p = state.preds[i];
      if (V.lat[p.v] === null || (last && p.v === last.v)) continue;
      const [x, y] = this.screenOf(p.v);
      this.pin(x, y, i + 1, i === state.hl || p.v === state.selected, i >= 5);
      pts.push([x, y - 16, p.v]);
    }
    // 7. hover / selection ring
    for (const v of [this.hover, state.selected]) {
      if (v < 0 || predSet.has(v) || tripSet.has(v) || V.lat[v] === null) continue;
      const [x, y] = this.screenOf(v);
      c.strokeStyle = "#2C2218"; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, big ? 14 : 9, 0, 7); c.stroke();
    }
  }
  pin(x, y, n, hot, small) {
    const c = this.ctx, s = (hot ? 1.25 : small ? .78 : 1);
    c.save(); c.translate(x, y); c.scale(s, s);
    c.shadowColor = hot ? "rgba(201,150,42,.7)" : "rgba(44,34,24,.35)"; c.shadowBlur = hot ? 18 : 6; c.shadowOffsetY = hot ? 0 : 2;
    c.beginPath(); c.moveTo(0, 0); c.bezierCurveTo(-3, -7, -12, -12, -12, -22); c.arc(0, -22, 12, Math.PI, 0); c.bezierCurveTo(12, -12, 3, -7, 0, 0);
    const top = n <= 3 || hot;
    if (top) { const gr = c.createLinearGradient(0, -34, 0, 0); gr.addColorStop(0, "#E8D090"); gr.addColorStop(1, "#C9962A"); c.fillStyle = gr; }
    else c.fillStyle = "#2C2218";
    c.fill();
    c.shadowColor = "transparent"; c.strokeStyle = "#FDFAF5"; c.lineWidth = 1.5; c.stroke();
    c.fillStyle = top ? "#2C2218" : "#FDFAF5"; c.font = 'italic 500 13px "Playfair Display", Georgia, serif'; c.textAlign = "center"; c.textBaseline = "middle";
    c.fillText(n, 0, -21.5); c.textAlign = "left";
    c.restore();
  }
  nearest(px, py) {
    let best = -1, bd = 16 * 16;
    for (const [x, y, v] of this.pts || []) { const d = (x - px) ** 2 + (y - py) ** 2; if (d <= bd) { bd = d; best = v; } }
    return best;
  }
  bind() {
    const cv = this.cv, ptrs = new Map();
    let moved = false, downAt = 0;
    cv.addEventListener("pointerdown", e => {
      cv.setPointerCapture(e.pointerId); ptrs.set(e.pointerId, [e.offsetX, e.offsetY]); moved = false; downAt = performance.now();
      cancelAnimationFrame(this.anim); $("#tip").hidden = true;
    });
    cv.addEventListener("pointermove", e => {
      if (ptrs.has(e.pointerId)) {
        const [px, py] = ptrs.get(e.pointerId);
        if (ptrs.size === 2) {
          const [a, b] = [...ptrs.values()], d0 = Math.hypot(a[0] - b[0], a[1] - b[1]);
          ptrs.set(e.pointerId, [e.offsetX, e.offsetY]);
          const [a2, b2] = [...ptrs.values()], d1 = Math.hypot(a2[0] - b2[0], a2[1] - b2[1]);
          if (d0 > 0) this.zoomAt(Math.log2(d1 / d0), (a2[0] + b2[0]) / 2, (a2[1] + b2[1]) / 2);
          moved = true; return;
        }
        const dx = e.offsetX - px, dy = e.offsetY - py;
        if (!moved && Math.abs(dx) + Math.abs(dy) < 4) return;
        moved = true; cv.classList.add("dragging");
        this.cx -= dx; this.cy -= dy; ptrs.set(e.pointerId, [e.offsetX, e.offsetY]); this.draw(); return;
      }
      if (e.pointerType !== "mouse") return;
      const v = this.nearest(e.offsetX, e.offsetY);
      if (v !== this.hover) { this.hover = v; cv.classList.toggle("pointing", v >= 0); this.draw(); }
      const tip = $("#tip");
      if (v >= 0 && v !== state.selected) {
        const m = this.city, V = m.venues;
        tip.innerHTML = `<b>${esc(V.name[v])}</b><span>${esc(m.meta.categories[V.cat[v]])} · ${fmtN(V.n[v])} check-ins</span>`;
        const [x, y] = this.screenOf(v); tip.style.left = x + "px"; tip.style.top = y + "px"; tip.hidden = false;
      } else tip.hidden = true;
    });
    const up = e => {
      if (!ptrs.has(e.pointerId)) return;
      ptrs.delete(e.pointerId); cv.classList.remove("dragging");
      if (!moved && e.type === "pointerup" && performance.now() - downAt < 600) {
        const v = this.nearest(e.offsetX, e.offsetY);
        select(v >= 0 ? v : -1);
      }
    };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    cv.addEventListener("pointerleave", () => { $("#tip").hidden = true; if (this.hover >= 0) { this.hover = -1; this.draw(); } });
    cv.addEventListener("wheel", e => { e.preventDefault(); this.zoomAt(-e.deltaY * (e.deltaMode ? .05 : .0022), e.offsetX, e.offsetY); }, { passive: false });
    cv.addEventListener("dblclick", e => this.zoomAt(1, e.offsetX, e.offsetY));
    cv.addEventListener("keydown", e => {
      const st = 100, mv = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, -st], ArrowDown: [0, st] }[e.key];
      if (e.key === "+" || e.key === "=") this.zoomAt(.5); else if (e.key === "-") this.zoomAt(-.5);
      else if (e.key === "Escape") select(-1);
      else if (mv) { e.preventDefault(); this.cx += mv[0]; this.cy += mv[1]; this.draw(); }
    });
    const zb = dz => () => { const s = this.scale(this.z + dz) / this.scale(); this.flyTo({ z: this.z + dz, cx: this.cx * s, cy: this.cy * s }, 250); };
    $("#zin").onclick = zb(1); $("#zout").onclick = zb(-1);
  }
}

// ============================================================ app
const map = new MapView($("#map"));
const model = () => state.models[state.city];
let toastT = 0;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toastT); toastT = setTimeout(() => t.hidden = true, 2600); }

function prepare(m) {
  const V = m.venues, N = V.n.length;
  m.ux = new Float64Array(N); m.uy = new Float64Array(N);
  for (let v = 0; v < N; v++) if (V.lat[v] !== null) [m.ux[v], m.uy[v]] = map.unit(V.lat[v], V.lon[v]);
  m.priv = Uint8Array.from(V.private.map((p, v) => p || V.lat[v] === null ? 1 : 0));
  const catGroup = m.meta.categories.map(groupOf);
  m.grp = V.cat.map(c => catGroup[c]);
  m.lower = V.name.map(s => s.toLowerCase());
}

async function loadCity(city, { keepView = false } = {}) {
  state.city = city;
  $$("[data-city]").forEach(b => b.setAttribute("aria-checked", b.dataset.city === city));
  $("#q").placeholder = `Search places in ${cityName(city)}`;
  history.replaceState(null, "", HASH[city] || location.pathname + location.search);
  placeSlider();
  if (!state.models[city]) {
    if (booted) toast(`Loading ${cityName(city)}…`);
    const m = await CityModel.loadBase(`data/${city}`);
    if (!booted) $("#loading-msg").textContent = `Placing ${m.V.toLocaleString()} places on the map…`;
    prepare(m);
    state.models[city] = m;
    m.loadLSTM().then(() => { if (state.city === city) update(); }).catch(() => {});
  }
  const m = model();
  map.setCity(m);
  state.trip = []; state.preds = []; state.selected = -1; state.filter = null; closePop();
  renderChips();
  $("#starts").innerHTML = m.meta.landmarks.filter(l => !m.priv[l.v]).slice(0, 8)
    .map(l => `<button type="button" data-v="${l.v}">${esc(l.name)}</button>`).join("");
  $$("#starts button").forEach(b => b.onclick = () => addStop(+b.dataset.v));
  if (!keepView) {
    const b = m.meta.bounds, [x0, y0] = map.unit(b[2], b[1]), [x1, y1] = map.unit(b[0], b[3]);
    Object.assign(map, map.fitUnits([[x0, y0], [x1, y1]], 13)); map.draw();
  }
  const first = m.meta.landmarks.find(l => l.name === START[city]) || m.meta.landmarks.find(l => !m.priv[l.v]);
  if (first) addStop(first.v);
  else update();
  // warm the other city in the background
  const idle = window.requestIdleCallback ? cb => requestIdleCallback(cb) : cb => setTimeout(cb, 1500);
  for (const { code: other } of CITY_LIST) if (!state.models[other])
    idle(() => CityModel.loadBase(`data/${other}`).then(o => { prepare(o); state.models[other] ||= o; }).catch(() => {}));
}

function renderChips() {
  $("#chips").innerHTML = FILTER_CHIPS.map(g => `<button type="button" class="chip" data-g="${g}" aria-pressed="${state.filter?.group === g}">${iconSvg(g)}${GROUP_INFO[g].label}</button>`).join("")
    + (state.filter?.cat !== undefined ? `<button type="button" class="chip" data-cat aria-pressed="true">${esc(model().meta.categories[state.filter.cat])} ✕</button>` : "");
  $$("#chips [data-g]").forEach(b => b.onclick = () => { state.filter = state.filter?.group === b.dataset.g ? null : { group: b.dataset.g }; renderChips(); map.draw(); });
  $$("#chips [data-cat]").forEach(b => b.onclick = () => { state.filter = null; renderChips(); map.draw(); });
}

const stopTime = i => state.start + i * state.gap;
const toT = h => REF_DAY[state.weekend] / 1000 + Math.round(h * 3600);

function addStop(v) {
  const m = model();
  if (v < 0 || m.priv[v]) return;
  if (state.trip.length && state.trip[state.trip.length - 1].v === v) { toast("That's already your latest stop."); return; }
  state.trip.push({ v });
  closePop();
  update();
  map.pulseUntil = performance.now() + 1400;
  map.centreOn(v);
}

// ------------------------------------------------ place panel with photos
const gal = { items: [], i: 0 };
let tileWarned = false;
function tileWarning() {
  if (tileWarned) return;
  tileWarned = true;
  toast("The street map couldn't load on this page. Open the GitHub Pages link to see the roads.");
}

function select(v) {
  state.selected = v;
  if (v < 0) { closePlace(); map.draw(); return; }
  $("#tip").hidden = true;
  const m = model(), V = m.venues, g = m.grp[v];
  const pi = state.preds.findIndex(p => p.v === v);
  const inTrip = state.trip.some(s => s.v === v), isLast = state.trip.length && state.trip[state.trip.length - 1].v === v;
  const panel = $("#panel"), sec = $("#place");
  $("#place-cat").innerHTML = `${iconSvg(g)}${esc(m.meta.categories[V.cat[v]])}`;
  $("#place-cat").style.setProperty("--c", GROUP_INFO[g].color);
  $("#place-name").textContent = V.name[v];
  $("#place-meta").innerHTML = `${fmtN(V.n[v])} check-ins in the data${pi >= 0 ? ` · <em>prediction ${pi + 1}, ${(state.preds[pi].p * 100).toFixed(1)}%</em>` : ""}${inTrip ? " · in your trip" : ""}`;
  const add = $("#place-add");
  add.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M11.25 5h1.5v6.25H19v1.5h-6.25V19h-1.5v-6.25H5v-1.5h6.25z"/></svg>${isLast ? "Your latest stop" : state.trip.length ? "Add as next stop" : "Begin the trip here"}`;
  add.disabled = !!isLast;
  add.onclick = () => addStop(v);
  $("#place-wiki").innerHTML = "";
  $("#place-note").textContent = "";
  gal.items = []; gal.i = 0; gal.v = v;
  $("#hero").className = "hero loading"; $("#hero").innerHTML = ""; $("#thumbs").innerHTML = ""; $("#credit").textContent = ""; $("#gal-count").textContent = "";
  $$(".gal-nav").forEach(b => b.hidden = true);
  sec.hidden = false; panel.classList.add("placing", "expanded");
  $("#sheet-handle").setAttribute("aria-expanded", "true");
  $(".panel-scroll").scrollTop = 0;
  map.centreOn(v, Math.max(map.z, 15));
  const landmark = !!V.landmark[v];
  placeMedia({ id: v, name: V.name[v], lat: V.lat[v], lon: V.lon[v], landmark, cityName: cityName(state.city) })
    .then(res => {
      if (gal.v !== v || state.selected !== v) return;
      gal.items = res.photos;
      showPhoto(0);
      if (res.wiki?.extract) $("#place-wiki").innerHTML = `<p>${esc(res.wiki.extract)}</p><a href="${esc(res.wiki.url)}" target="_blank" rel="noopener">Read about ${esc(res.wiki.title)} on Wikipedia</a>`;
      const near = `${res.radius} m`;
      $("#place-note").textContent = landmark
        ? `Photos: the Wikipedia article's image, then Wikimedia Commons photos taken within ${near}.`
        : `This place's name comes from its category and neighbourhood, so these Wikimedia Commons photos show the spot and its surroundings (taken within ${near}).`;
    })
    .catch(() => {
      if (gal.v !== v) return;
      gal.items = []; showPhoto(0, "Photos couldn't be loaded here. They appear on the GitHub Pages site.");
    });
  add.focus({ preventScroll: true });
  map.draw();
}

function showPhoto(i, emptyMsg) {
  const n = gal.items.length, hero = $("#hero");
  hero.className = "hero";
  $$(".gal-nav").forEach(b => b.hidden = n < 2);
  if (!n) {
    const g = model().grp[gal.v];
    hero.innerHTML = `<div class="none" style="--c:${GROUP_INFO[g].color}">${iconSvg(g)}<span>${esc(emptyMsg || "No photos have been shared near this spot yet.")}</span></div>`;
    $("#thumbs").innerHTML = ""; $("#credit").textContent = ""; $("#gal-count").textContent = "";
    return;
  }
  gal.i = (i + n) % n;
  const it = gal.items[gal.i];
  hero.innerHTML = `<img src="${esc(it.src)}" alt="${esc(it.title)}" referrerpolicy="no-referrer">`;
  hero.querySelector("img").onerror = () => { gal.items.splice(gal.i, 1); showPhoto(gal.i); };
  $("#gal-count").textContent = `${gal.i + 1} / ${n}`;
  $("#credit").innerHTML = `<a href="${esc(it.page)}" target="_blank" rel="noopener">${esc(it.credit)}</a> · ${esc(it.license)}`;
  const th = $("#thumbs");
  if (th.childElementCount !== n) {
    th.innerHTML = gal.items.map((p, k) => `<button type="button" role="option" data-k="${k}" aria-label="Photo ${k + 1}"><img src="${esc(p.src)}" alt="" loading="lazy" referrerpolicy="no-referrer"></button>`).join("");
    th.querySelectorAll("button").forEach(b => b.onclick = () => showPhoto(+b.dataset.k));
  }
  th.querySelectorAll("button").forEach((b, k) => b.setAttribute("aria-selected", k === gal.i));
  th.children[gal.i]?.scrollIntoView({ block: "nearest", inline: "nearest" });
  // warm the next photo
  if (n > 1) { const nx = new Image(); nx.referrerPolicy = "no-referrer"; nx.src = gal.items[(gal.i + 1) % n].src; }
}
$("#gal-prev").onclick = () => showPhoto(gal.i - 1);
$("#gal-next").onclick = () => showPhoto(gal.i + 1);
$("#hero").onclick = () => {
  const it = gal.items[gal.i]; if (!it) return;
  $("#lb-img").src = it.src; $("#lb-img").alt = it.title;
  $("#lb-cap").innerHTML = `${esc(it.title)} · <a href="${esc(it.page)}" target="_blank" rel="noopener">${esc(it.credit)}, ${esc(it.license)}</a>`;
  $("#lightbox").hidden = false; $("#lb-close").focus();
};
const closeLightbox = () => { $("#lightbox").hidden = true; $("#hero").focus?.(); };
$("#lb-close").onclick = closeLightbox;
$("#lightbox").onclick = e => { if (e.target.id === "lightbox") closeLightbox(); };
addEventListener("keydown", e => {
  if (!$("#lightbox").hidden) {
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowRight") { showPhoto(gal.i + 1); $("#hero").onclick(); }
    else if (e.key === "ArrowLeft") { showPhoto(gal.i - 1); $("#hero").onclick(); }
  } else if (e.key === "Escape" && !$("#place").hidden) closePlace();
});

function closePlace() {
  state.selected = -1; gal.v = -1;
  $("#place").hidden = true; $("#panel").classList.remove("placing");
  map.draw();
}
const closePop = closePlace;
function placePopup() {}
$("#place-back").onclick = closePlace;
$("#place-close").onclick = closePlace;

function update(compare = false) {
  const m = model(); if (!m) return;
  const V = m.venues, n = state.trip.length;
  // trip timeline
  const rmSvg = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6.4 5 12 10.6 17.6 5 19 6.4 13.4 12l5.6 5.6-1.4 1.4-5.6-5.6L6.4 19 5 17.6 10.6 12 5 6.4z"/></svg>`;
  const grew = n > (state.shownStops || 0); state.shownStops = n;
  $("#trip").innerHTML = state.trip.map((s, i) => `<li class="${grew && i === n - 1 ? "fresh" : ""}"><span class="t">${fmtH(stopTime(i))}</span><span class="dot"><i></i></span>
      <span class="info"><span class="nm">${esc(V.name[s.v])}</span><span class="sub">${esc(m.meta.categories[V.cat[s.v]])}</span></span>
      <button class="icon-btn rm" type="button" data-i="${i}" aria-label="Remove ${esc(V.name[s.v])}">${rmSvg}</button></li>`).join("")
    + (n ? `<li class="next"><span class="t">${fmtH(stopTime(n))}</span><span class="dot"><i></i></span>
      <span class="info"><span class="nm">Next stop?</span><span class="sub">See the predictions below</span></span><span></span></li>` : "");
  $$("#trip .rm").forEach(b => b.onclick = () => { state.trip.splice(+b.dataset.i, 1); closePop(); update(); });
  $("#trip-empty").hidden = n > 0; $("#clear").hidden = n === 0;

  // predictions
  let mdl = state.model;
  const waiting = (mdl === "lstm" || mdl === "ensemble") && !m.hasLSTM;
  if (waiting) mdl = "bayes";
  $("#model-note").textContent = waiting ? "Loading the neural network (about 2 MB). Showing the Bayesian model until it's ready." : MODEL_NOTE[state.model];
  const ul = $("#preds");
  $("#preds-empty").hidden = n > 0;
  if (!n) { state.preds = []; state.lastKey = ""; ul.innerHTML = ""; telemetry(null); map.draw(); return; }
  const trip = state.trip.map((s, i) => ({ v: s.v, t: toT(stopTime(i)) }));
  const th = stopTime(n), target = { t: toT(th), hour: Math.floor(((th % 24) + 24) % 24), weekend: state.weekend };
  const t0 = performance.now();
  state.preds = m.predict(mdl, trip, target, 10);
  const ms = performance.now() - t0;
  const lastV = trip[n - 1].v, d = m.distFrom(lastV), max = state.preds[0]?.p || 1;
  // timing tower: compare with the previous ranking when only the model, day or time changed
  const key = state.trip.map(x => x.v).join(","), same = key === state.lastKey;
  const showDelta = same && compare;
  const prevRank = showDelta ? state.lastRank : null, prevW = same ? state.lastW : new Map();
  const W = new Map(state.preds.map(p => [p.v, Math.max(4, 100 * p.p / max)]));
  ul.classList.toggle("fresh", !same);
  ul.innerHTML = state.preds.map((p, i) => {
    const g = m.grp[p.v], stay = p.v === lastV;
    let delta = "";
    if (prevRank) {
      const was = prevRank.get(p.v);
      delta = was === undefined ? `<small class="new">new</small>` : was > i ? `<small class="up">▲ ${was - i}</small>` : was < i ? `<small class="down">▼ ${i - was}</small>` : `<small class="same">–</small>`;
    }
    return `<li tabindex="0" data-i="${i}" data-v="${p.v}" style="--i:${i}" aria-label="Position ${i + 1}: ${esc(V.name[p.v])}, ${(p.p * 100).toFixed(1)} percent. Press Enter to add it to your trip.">
      <span class="pos">${i + 1}${delta}</span>
      <span class="info"><span class="nm">${stay ? "Check in again here" : esc(V.name[p.v])}</span>
        <span class="sub" style="--c:${GROUP_INFO[g].color}">${iconSvg(g)}${esc(m.meta.categories[V.cat[p.v]])}${stay ? "" : ` · ${fmtD(d[p.v])}`}</span></span>
      <span class="p">${(p.p * 100).toFixed(1)}<sup>%</sup><span class="bar"><i data-w="${W.get(p.v)}" style="width:${prevW.get(p.v) ?? 0}%"></i></span></span></li>`;
  }).join("") + `<li class="foot">${m.V.toLocaleString()} places ranked for ${fmtH(th)}, in ${Math.max(1, Math.round(ms))} ms on your device.</li>`;
  requestAnimationFrame(() => requestAnimationFrame(() => $$("#preds .bar i").forEach(b => b.style.width = b.dataset.w + "%")));
  state.lastKey = key; state.lastRank = new Map(state.preds.map((p, i) => [p.v, i])); state.lastW = W;
  $$("#preds li[data-v]").forEach(li => {
    const i = +li.dataset.i, v = +li.dataset.v;
    li.onclick = () => addStop(v);
    li.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); addStop(v); } };
    li.onmouseenter = li.onfocus = () => { state.hl = i; map.draw(); };
    li.onmouseleave = li.onblur = () => { state.hl = -1; map.draw(); };
  });
  telemetry({ n, th, ms, p1: state.preds[0]?.p });
  map.draw();
}

// ============================================================ telemetry, city slider, cursor
const hav = (a, b, V) => {
  const r = Math.PI / 180, la1 = V.lat[a] * r, la2 = V.lat[b] * r;
  const h = Math.sin((la2 - la1) / 2) ** 2 + Math.cos(la1) * Math.cos(la2) * Math.sin((V.lon[b] - V.lon[a]) * r / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(Math.min(1, h)));
};
function setTm(id, val) {
  const el = $(id); if (el.textContent === val) return;
  el.textContent = val; el.classList.remove("flash"); void el.offsetWidth; el.classList.add("flash");
}
function telemetry(t) {
  const m = model(), V = m.venues;
  let km = 0;
  for (let i = 1; i < state.trip.length; i++) km += hav(state.trip[i - 1].v, state.trip[i].v, V);
  setTm("#tm-stops", String(state.trip.length));
  setTm("#tm-dist", km ? fmtD(km) : "0 km");
  setTm("#tm-next", t ? fmtH(t.th) : "--:--");
  setTm("#tm-p1", t && t.p1 ? `${(t.p1 * 100).toFixed(1)}%` : "--");
  setTm("#tm-ms", t ? `${Math.max(1, Math.round(t.ms))} ms` : "-- ms");
}
function placeSlider() {
  const b = $(`[data-city="${state.city}"]`), sl = $(".city .slider");
  if (!b || !sl) return;
  sl.style.width = b.offsetWidth + "px"; sl.style.transform = `translateX(${b.offsetLeft}px)`;
}
addEventListener("resize", placeSlider);
document.fonts?.ready.then(placeSlider);

if (matchMedia("(pointer: fine)").matches) {
  // gold dot follows the pointer exactly; the ring trails behind it
  document.body.classList.add("has-cursor");
  const dot = $("#cursor"), ring = $("#cursor-ring"), lab = ring.querySelector("span"), cv = $("#map"), body = document.body;
  let mx = -100, my = -100, rx = -100, ry = -100, raf = 0;
  const loop = () => {
    rx += (mx - rx) * .14; ry += (my - ry) * .14;
    ring.style.transform = `translate(${rx}px, ${ry}px)`;
    raf = Math.abs(mx - rx) + Math.abs(my - ry) > .2 ? requestAnimationFrame(loop) : 0;
  };
  addEventListener("pointermove", e => {
    if (e.pointerType !== "mouse") return;
    mx = e.clientX; my = e.clientY; dot.style.transform = `translate(${mx}px, ${my}px)`;
    if (reduceMotion) { rx = mx; ry = my; ring.style.transform = dot.style.transform; } else if (!raf) raf = requestAnimationFrame(loop);
    body.classList.remove("cur-off");
    const hot = e.target.closest?.("button, a, select, input, label, [data-v], .chip");
    body.classList.toggle("cur-hot", !!hot && e.target !== cv);
    const v = e.target === cv ? map.hover : -1;
    body.classList.toggle("cur-place", v >= 0);
    if (v >= 0) { const pi = state.preds.findIndex(p => p.v === v); lab.textContent = pi >= 0 ? `Prediction ${pi + 1}` : "Select"; }
  });
  document.addEventListener("pointerleave", () => body.classList.add("cur-off"));
}

// ============================================================ search
let suggIdx = -1, suggItems = [];
function runSearch() {
  const q = $("#q").value.trim().toLowerCase(), box = $("#sugg"), m = model();
  $("#q-clear").hidden = !q;
  if (!q || !m) { box.hidden = true; $(".searchbox").setAttribute("aria-expanded", "false"); return; }
  const V = m.venues, out = [];
  // categories first if they match
  m.meta.categories.forEach((c, ci) => {
    if (!c.toLowerCase().includes(q) || /private/i.test(c)) return;
    const count = V.cat.reduce((a, x, v) => a + (x === ci && !m.priv[v]), 0);
    if (count) out.push({ kind: "cat", ci, label: c, sub: `Show all ${count} on the map`, score: c.toLowerCase().startsWith(q) ? 0 : 1, g: groupOf(c) });
  });
  const places = [];
  for (let v = 0; v < m.lower.length && places.length < 200; v++) {
    if (m.priv[v]) continue;
    const at = m.lower[v].indexOf(q); if (at < 0) continue;
    places.push({ kind: "place", v, label: V.name[v], sub: `${m.meta.categories[V.cat[v]]} · ${fmtN(V.n[v])} check-ins`, score: (V.landmark[v] ? 0 : 2) + (at === 0 ? 0 : 1) + v / 1e5, g: m.grp[v], at });
  }
  places.sort((a, b) => a.score - b.score);
  suggItems = [...out.sort((a, b) => a.score - b.score).slice(0, 2), ...places.slice(0, 7)];
  suggIdx = suggItems.length ? 0 : -1;
  const hi = s => { const i = s.toLowerCase().indexOf(q); return i < 0 ? esc(s) : esc(s.slice(0, i)) + "<mark>" + esc(s.slice(i, i + q.length)) + "</mark>" + esc(s.slice(i + q.length)); };
  box.innerHTML = suggItems.length ? suggItems.map((s, i) => `<li role="option" id="sg${i}" aria-selected="${i === suggIdx}" data-i="${i}">
      ${iconSvg(s.g)}<span><span class="nm">${hi(s.label)}</span><br><span class="sub">${esc(s.sub)}</span></span></li>`).join("")
    : `<li class="none">No places match “${esc(q)}”.</li>`;
  box.querySelectorAll("svg").forEach(s => { s.style.cssText += ";width:22px;height:22px;flex:none;color:var(--c)"; });
  box.hidden = false; $(".searchbox").setAttribute("aria-expanded", "true");
  $$("#sugg li[data-i]").forEach(li => li.onmousedown = e => { e.preventDefault(); pickSugg(+li.dataset.i); });
}
function pickSugg(i) {
  const s = suggItems[i]; if (!s) return;
  $("#sugg").hidden = true; $(".searchbox").setAttribute("aria-expanded", "false");
  if (s.kind === "cat") {
    state.filter = { cat: s.ci }; renderChips(); $("#q").value = ""; $("#q-clear").hidden = true;
    const m = model(), pts = [];
    m.venues.cat.forEach((c, v) => { if (c === s.ci && !m.priv[v]) pts.push([m.ux[v], m.uy[v]]); });
    map.flyTo(map.fitUnits(pts, 15));
    toast(`Showing ${pts.length} ${s.label} places. Select one to add it.`);
  } else {
    $("#q").value = s.label; $("#q").blur();
    select(s.v); map.centreOn(s.v, Math.max(map.z, 15));
  }
}
$("#q").addEventListener("input", runSearch);
$("#q").addEventListener("focus", () => { if ($("#q").value) runSearch(); });
$("#q").addEventListener("blur", () => setTimeout(() => { $("#sugg").hidden = true; }, 120));
$("#q").addEventListener("keydown", e => {
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault(); if (!suggItems.length) return;
    suggIdx = (suggIdx + (e.key === "ArrowDown" ? 1 : -1) + suggItems.length) % suggItems.length;
    $$("#sugg li[data-i]").forEach((li, i) => li.setAttribute("aria-selected", i === suggIdx));
    $("#q").setAttribute("aria-activedescendant", `sg${suggIdx}`);
  } else if (e.key === "Enter") { e.preventDefault(); pickSugg(Math.max(0, suggIdx)); }
  else if (e.key === "Escape") { $("#q").value = ""; runSearch(); }
});
$("#q-clear").onclick = () => { $("#q").value = ""; runSearch(); $("#q").focus(); };

// ============================================================ controls
function renderCities() {
  const box = $(".city");
  box.querySelectorAll("[data-city]").forEach(b => b.remove());
  for (const c of CITY_LIST) {
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("role", "radio"); b.dataset.city = c.code; b.textContent = c.name;
    b.setAttribute("aria-checked", c.code === state.city);
    b.onclick = () => { if (c.code !== state.city) loadCity(c.code); };
    box.appendChild(b);
  }
  placeSlider();
}
$$("[data-model]").forEach(b => b.onclick = () => {
  state.model = b.dataset.model; $$("[data-model]").forEach(x => x.setAttribute("aria-checked", x === b)); update(true);
});
$$("[data-day]").forEach(b => b.onclick = () => {
  state.weekend = +b.dataset.day; $$("[data-day]").forEach(x => x.setAttribute("aria-checked", x === b)); update(true);
});
$("#start-hour").innerHTML = Array.from({ length: 24 }, (_, h) => `<option value="${h}" ${h === 10 ? "selected" : ""}>${fmtH(h)}</option>`).join("");
$("#start-hour").onchange = e => { state.start = +e.target.value; update(true); };
$("#gap").onchange = e => { state.gap = +e.target.value; update(true); };
$("#clear").onclick = () => { state.trip = []; closePop(); update(); };
$("#locate").onclick = () => {
  const m = model(); if (!m) return;
  const vs = [...state.trip.map(s => s.v), ...state.preds.slice(0, 5).map(p => p.v)].filter(v => !m.priv[v]);
  if (vs.length) map.flyTo(map.fitUnits(vs.map(v => [m.ux[v], m.uy[v]]), 16));
};
// drawer
const drawer = open => { $("#drawer").hidden = $("#scrim").hidden = !open; (open ? $("#drawer-close") : $("#menu-btn")).focus(); };
$("#menu-btn").onclick = () => drawer(true);
$("#drawer-close").onclick = $("#scrim").onclick = () => drawer(false);
addEventListener("keydown", e => { if (e.key === "Escape" && !$("#drawer").hidden) drawer(false); });
// bottom sheet
$("#sheet-handle").onclick = () => {
  const ex = $("#panel").classList.toggle("expanded"); $("#sheet-handle").setAttribute("aria-expanded", ex);
};

// ============================================================ boot
let booted = false;
const minShow = new Promise(res => setTimeout(res, reduceMotion ? 0 : 1600));
const citiesReady = fetch("data/cities.json").then(r => r.ok ? r.json() : null).then(l => { if (l?.length) CITY_LIST = l; }).catch(() => {});
Promise.all([citiesReady.then(() => {
  const want = Object.keys(HASH).find(k => HASH[k] && HASH[k] === location.hash.toLowerCase());
  state.city = CITY_LIST.some(c => c.code === want) ? want : CITY_LIST[0].code;
  renderCities();
  return loadCity(state.city);
}), minShow]).then(() => {
  const L = $("#loading");
  $("#loading-msg").textContent = `${model().V.toLocaleString()} places ready`;
  setTimeout(() => { L.classList.add("done"); booted = true; $("#locate").click(); }, reduceMotion ? 0 : 350);
}).catch(err => {
  $("#loading-msg").textContent = "Couldn't load the map data. Check your connection and reload the page.";
  console.error(err);
});
