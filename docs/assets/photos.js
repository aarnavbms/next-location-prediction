// Photos and a short description for a place, from Wikipedia and Wikimedia Commons (free, no key, CORS-enabled).
// Landmarks get their Wikipedia article (lead image + summary). Every place gets geotagged Commons photos
// taken near its coordinates. Venue names in the check-in data are inferred, so for ordinary venues the photos
// show the spot and its surroundings, and the panel says so.

// Landmark name (as shown on the map) -> English Wikipedia title, where the two differ.
const WIKI_TITLE = {
  "Penn Station": "Pennsylvania Station (New York City)",
  "JFK Airport": "John F. Kennedy International Airport",
  "Union Square": "Union Square, Manhattan",
  "Prospect Park": "Prospect Park (Brooklyn)",
  "The High Line": "High Line",
  "The Metropolitan Museum of Art": "Metropolitan Museum of Art",
  "Museum of Modern Art (MoMA)": "Museum of Modern Art",
  "Meiji Jingu Shrine": "Meiji Shrine",
  "Imperial Palace": "Tokyo Imperial Palace",
  "Senso-ji Temple": "Sensō-ji",
  "Kabukicho": "Kabukichō",
  "Harajuku (Takeshita St.)": "Takeshita Street",
  "Majestic Bus Station": "Kempegowda Bus Station",
  "MG Road": "Mahatma Gandhi Road, Bangalore",
  "Commercial Street": "Commercial Street, Bangalore",
  "Lalbagh Botanical Garden": "Lal Bagh",
  "Mantri Square Mall": "Mantri Square",
};

const cache = new Map();
const api = (base, params) => `${base}?${new URLSearchParams({ format: "json", formatversion: "2", origin: "*", ...params })}`;
const strip = html => { const d = document.createElement("div"); d.innerHTML = html || ""; return d.textContent.trim().replace(/\s+/g, " "); };
const getJSON = async (url, signal) => { const r = await fetch(url, { signal }); if (!r.ok) throw new Error(r.status); return r.json(); };

async function wikiSummary(name, cityName, signal) {
  const tryTitle = async t => {
    const j = await getJSON(`https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(t.replace(/ /g, "_"))}`, signal);
    return j.type === "standard" ? j : null;
  };
  let s = null;
  try { s = await tryTitle(WIKI_TITLE[name] || name); } catch (e) { if (e.name === "AbortError") throw e; }
  if (!s) {   // fall back to the top search hit for "<name> <city>"
    const q = await getJSON(api("https://en.wikipedia.org/w/api.php", { action: "query", list: "search", srsearch: `${name} ${cityName}`, srlimit: "1" }), signal);
    const t = q.query?.search?.[0]?.title;
    if (t) try { s = await tryTitle(t); } catch (e) { if (e.name === "AbortError") throw e; }
  }
  if (!s) return null;
  // a 960 px copy instead of the full original (often 2,000+ px and several MB)
  const ow = s.originalimage?.width || 0, t = s.thumbnail?.source;
  const image = ow > 960 && t && /\/\d+px-/.test(t) ? t.replace(/\/\d+px-/, "/960px-") : (s.originalimage?.source || t);
  return { title: s.title, extract: s.extract, url: s.content_urls?.desktop?.page, image, thumb: t };
}

const SKIP = /\b(map|logo|plan|diagram|flag|coat of arms|seal|icon|chart|locator|route|schematic)\b|\.(svg|pdf|tiff?|gif|webm|ogv)$/i;

async function commonsNear(lat, lon, radius, signal) {
  const j = await getJSON(api("https://commons.wikimedia.org/w/api.php", {
    action: "query", generator: "geosearch", ggsnamespace: "6", ggscoord: `${lat}|${lon}`, ggsradius: String(radius), ggslimit: "30",
    prop: "imageinfo", iiprop: "url|mime|extmetadata", iiurlwidth: "960", iiextmetadatafilter: "Artist|LicenseShortName|ObjectName",
  }), signal);
  return (j.query?.pages || [])
    .filter(p => p.imageinfo?.[0] && /image\/(jpeg|png|webp)/.test(p.imageinfo[0].mime) && !SKIP.test(p.title))
    .sort((a, b) => (a.index ?? 0) - (b.index ?? 0))
    .map(p => {
      const ii = p.imageinfo[0], md = ii.extmetadata || {};
      return { src: ii.thumburl || ii.url, page: ii.descriptionurl,
               title: strip(md.ObjectName?.value) || p.title.replace(/^File:/, "").replace(/\.[a-z]+$/i, ""),
               credit: strip(md.Artist?.value).slice(0, 80) || "Unknown author", license: strip(md.LicenseShortName?.value) || "see file page" };
    });
}

// venue: {id, name, lat, lon, landmark, cityName}
export async function placeMedia(venue, signal) {
  const key = `${venue.cityName}:${venue.id}`;
  if (cache.has(key)) return cache.get(key);
  const job = (async () => {
    const [wiki, photos] = await Promise.all([
      venue.landmark ? wikiSummary(venue.name, venue.cityName, signal).catch(e => { if (e.name === "AbortError") throw e; return null; }) : null,
      (async () => {
        let r = venue.landmark ? 250 : 120, list = await commonsNear(venue.lat, venue.lon, r, signal);
        if (list.length < 4) { r = venue.landmark ? 600 : 350; list = await commonsNear(venue.lat, venue.lon, r, signal); }
        return { list: list.slice(0, 12), radius: r };
      })(),
    ]);
    const items = [];
    if (wiki?.image) items.push({ src: wiki.image, page: wiki.url, title: wiki.title, credit: "Lead image of the Wikipedia article", license: "via Wikipedia" });
    for (const p of photos.list) if (!items.some(x => x.src === p.src)) items.push(p);
    return { wiki, photos: items, radius: photos.radius };
  })();
  cache.set(key, job);
  job.catch(() => cache.delete(key));   // don't cache failures (e.g. a click that was superseded)
  return job;
}
