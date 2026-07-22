// Single API client — every component fetches through here.
// Uses the Next.js rewrite (/api/* -> FastAPI) so it works from a phone too
// (the phone hits the Next server, which proxies to the backend).
const BASE = "/api";

async function get(path) {
  const r = await fetch(`${BASE}${path}`, { cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

async function post(path) {
  const r = await fetch(`${BASE}${path}`, { method: "POST", cache: "no-store" });
  if (!r.ok) throw new Error(`${path} -> ${r.status}`);
  return r.json();
}

export const api = {
  health: () => get("/"),
  cities: () => get("/cities"),
  forecast: (slug, date) => get(`/forecast/${slug}${date ? `?date=${date}` : ""}`),
  history: (slug, lead = 1, days = 120) => get(`/history/${slug}?lead=${lead}&days=${days}`),
  leaderboard: (order = "worst") => get(`/leaderboard?order=${order}`),
  geoCities: () => get("/geo/cities"),
  geoWards: (slug) => get(`/geo/wards/${slug}`),
  geoStations: (slug) => get(`/geo/stations/${slug}`),
  geoGrid: (slug) => get(`/geo/grid/${slug}`),
  validation: (slug) => get(`/validation/${slug}`),
  metrics: () => get("/metrics"),
  attribution: (slug, lead = 1) => get(`/attribution/${slug}?lead=${lead}`),
  whatif: (slug, actions) => {
    const q = Object.entries(actions).filter(([, v]) => v)
      .map(([k, v]) => `${k}=${v}`).join("&");
    return get(`/whatif/${slug}${q ? `?${q}` : ""}`);
  },
  enforcement: (slug) => get(`/enforcement/${slug}`),
  advisory: (slug, lead = 1, persona = "citizen", lang = "en") =>
    get(`/advisory/${slug}?lead=${lead}&persona=${persona}&lang=${lang}`),
  sources: (slug, bucket) => get(`/sources/${slug}/${bucket}`),
  route: (slug, bucket) => get(`/route/${slug}/${bucket}`),
  // live data refresh (weather -> CAMS -> CPCB -> fires -> rebuild -> re-predict)
  refresh: (cities) => post(`/admin/refresh${cities ? `?cities=${cities}` : ""}`),
  refreshStatus: () => get("/admin/refresh/status"),
  freshness: () => get("/freshness"),
};

// Text color that stays readable ON TOP of each AQI band color
// (yellow/lime need dark text; green/orange/red/maroon take white).
export function aqiTextOn(bg) {
  return { "#84cc16": "#1a2e05", "#eab308": "#422006" }[bg] || "#ffffff";
}

export const AQI_BANDS = [
  { max: 50, label: "Good", color: "#22c55e" },
  { max: 100, label: "Satisfactory", color: "#84cc16" },
  { max: 200, label: "Moderate", color: "#eab308" },
  { max: 300, label: "Poor", color: "#f97316" },
  { max: 400, label: "Very Poor", color: "#ef4444" },
  { max: 9999, label: "Severe", color: "#7f1d1d" },
];

// CPCB AQI category -> color (shared by map, cards, chart)
export function aqiColor(cat) {
  return {
    Good: "#22c55e",
    Satisfactory: "#84cc16",
    Moderate: "#eab308",
    Poor: "#f97316",
    "Very Poor": "#ef4444",
    Severe: "#7f1d1d",
    Unknown: "#64748b",
  }[cat] || "#64748b";
}

export function aqiColorFromValue(aqi) {
  if (aqi == null) return "#64748b";
  if (aqi <= 50) return "#22c55e";
  if (aqi <= 100) return "#84cc16";
  if (aqi <= 200) return "#eab308";
  if (aqi <= 300) return "#f97316";
  if (aqi <= 400) return "#ef4444";
  return "#7f1d1d";
}
