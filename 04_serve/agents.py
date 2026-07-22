"""
agents.py — the four "intelligence plane" agents from doc 03 §5, computed for
real against the trained model + feature table. Imported by 04_serve/api.py.

  ATTRIBUTOR  attribution(slug, lead)  -> SHAP source-bucket shares (doc03 §5.1)
  SIMULATOR   whatif(slug, actions)    -> feature-knockout forecast delta (doc03 §3.2)
  ENFORCER    enforcement(slug)        -> ranked action queue (doc03 §5.2)
  ADVISOR     advisory(slug, ...)      -> persona x language health advisory (doc03 §5.3)

Everything reuses predict_lib (the tested model path) + table_a_daily.parquet
(the same features the model trained on), so nothing here is hard-coded.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
pl = load_module("04_serve/predict_lib.py")
lib = load_module("01_preprocess/pipeline_lib.py")

PROC = ROOT / "data" / "processed"


# ============================================================================
#  feature -> source bucket mapping (doc03 §5.1 buckets, wired to features.yaml)
# ============================================================================
def _bucket_for(f: str) -> str:
    if f.startswith("fire_") or "stubble" in f or "forest_fire" in f:
        return "biomass_fire"
    if f in ("no2", "no2_lag1", "cams_no2") or f in ("dow_sin", "dow_cos", "is_weekend"):
        return "traffic"
    if f in ("so2", "cams_so2", "co", "cams_co"):
        return "industry"
    if f in ("cams_dust", "cams_aod"):
        return "dust_construction"
    if f in ("is_diwali_window", "diwali_day_offset", "is_national_holiday",
             "nightlights", "is_covid_lockdown"):
        return "residential_waste"
    if f.startswith("pm25") or f in ("pm10", "pm10_lag1", "cams_pm25", "cams_pm10"):
        return "carryover"
    return "meteorology"   # blh/vent/wind/temp/rh/pressure/precip/cloud/fmet_*/o3/season/elevation


SOURCE_BUCKETS = ["traffic", "biomass_fire", "industry", "dust_construction",
                  "residential_waste"]
ALL_BUCKETS = SOURCE_BUCKETS + ["meteorology", "carryover"]
BUCKET_LABEL = {
    "traffic": "Traffic", "biomass_fire": "Biomass / stubble fires",
    "industry": "Industry", "dust_construction": "Dust / construction",
    "residential_waste": "Residential / waste", "meteorology": "Meteorology",
    "carryover": "Carryover (existing load)",
}
# doc03 §5.2 actionability weights
ACTIONABILITY = {"biomass_fire": 0.5, "traffic": 0.5, "industry": 0.7,
                 "dust_construction": 0.9, "residential_waste": 0.8,
                 "meteorology": 0.0, "carryover": 0.0}


@lru_cache(maxsize=8)
def _explainer(lead: int):
    import shap
    return shap.TreeExplainer(pl.load_models()[lead]["p50"])


@lru_cache(maxsize=1)
def _table():
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    return df


def _city_rows(slug: str, n: int = 45) -> pd.DataFrame:
    df = _table()
    d = df[df["city_slug"] == slug].sort_values("date")
    return d.tail(n)


# ---------------------------------------------------------------- ATTRIBUTOR
def attribution(slug: str, lead: int = 1, n: int = 45) -> dict:
    feats = pl.feature_list()
    rows = _city_rows(slug, n)
    if rows.empty:
        return {"error": f"no data for {slug}"}
    X = rows[feats].astype(float)
    sv = _explainer(lead).shap_values(X)          # (n_rows, n_feat)
    mean_abs = np.abs(np.asarray(sv)).mean(axis=0)  # per feature importance
    # group by bucket
    agg = {b: 0.0 for b in ALL_BUCKETS}
    for f, v in zip(feats, mean_abs):
        agg[_bucket_for(f)] += float(v)
    total = sum(agg.values()) or 1.0
    all_shares = {b: agg[b] / total for b in ALL_BUCKETS}
    # source-only shares (re-normalised among controllable emission sources)
    src_total = sum(agg[b] for b in SOURCE_BUCKETS) or 1.0
    src_shares = {b: agg[b] / src_total for b in SOURCE_BUCKETS}
    dominant = max(src_shares, key=src_shares.get)
    return {
        "city_slug": slug, "lead_days": lead, "n_days": int(len(rows)),
        "dominant_source": dominant,
        "dominant_label": BUCKET_LABEL[dominant],
        "source_shares": [
            {"bucket": b, "label": BUCKET_LABEL[b], "share": round(src_shares[b], 4)}
            for b in sorted(SOURCE_BUCKETS, key=lambda x: -src_shares[x])],
        "all_shares": [
            {"bucket": b, "label": BUCKET_LABEL[b], "share": round(all_shares[b], 4)}
            for b in sorted(ALL_BUCKETS, key=lambda x: -all_shares[x])],
        "meteorology_share": round(all_shares["meteorology"], 4),
        "carryover_share": round(all_shares["carryover"], 4),
        "note": ("Statistical (SHAP) attribution over the last "
                 f"{len(rows)} days. Emission-source shares are re-normalised "
                 "among controllable sources; meteorology & carryover shown separately."),
    }


# ---------------------------------------------------------------- SIMULATOR
# which features each intervention scales
INTERVENTION_FEATURES = {
    "reduce_fires": ["fire_cnt_500", "fire_frp_500", "fire_cnt_300", "fire_frp_300",
                     "fire_cnt_upwind", "fire_frp_upwind"],
    "reduce_traffic": ["no2", "no2_lag1", "cams_no2"],
    "reduce_industry": ["so2", "cams_so2", "co", "cams_co"],
    "reduce_dust": ["cams_dust", "cams_aod", "pm10", "pm10_lag1", "cams_pm10"],
}
# ventilation improvement multiplies BLH/wind (incl the forecast-met versions)
VENT_FEATURES = ["blh_mean", "blh_min", "vent_mean", "ws_mean",
                 "fmet_blh_mean_t1", "fmet_vent_mean_t1", "fmet_ws_mean_t1",
                 "fmet_blh_mean_t2", "fmet_vent_mean_t2", "fmet_ws_mean_t2",
                 "fmet_blh_mean_t3", "fmet_vent_mean_t3", "fmet_ws_mean_t3"]


def whatif(slug: str, actions: dict) -> dict:
    """
    actions: {"reduce_fires": 0.5, "reduce_traffic": 0.3, "improve_ventilation": 0.2, ...}
    value = fractional reduction (0.3 = cut 30%); improve_ventilation = fractional boost.
    Returns baseline vs simulated forecast per lead + delta (feature-knockout, doc03 §3.2).
    """
    feats = pl.feature_list()
    models = pl.load_models()
    rows = _city_rows(slug, 1)
    if rows.empty:
        return {"error": f"no data for {slug}"}
    base = rows[feats].astype(float).copy()
    sim = base.copy()
    applied = {}
    for act, frac in (actions or {}).items():
        frac = float(frac)
        if act == "improve_ventilation":
            for f in VENT_FEATURES:
                if f in sim.columns:
                    sim[f] = sim[f] * (1.0 + frac)
            applied[act] = frac
        elif act in INTERVENTION_FEATURES:
            for f in INTERVENTION_FEATURES[act]:
                if f in sim.columns:
                    sim[f] = sim[f] * (1.0 - frac)
            applied[act] = frac

    out = {"city_slug": slug, "actions": applied, "leads": {}}
    for h in pl.LEADS:
        b = float(np.expm1(models[h]["p50"].predict(base)[0]))
        s = float(np.expm1(models[h]["p50"].predict(sim)[0]))
        bi = pl.pm25_to_aqi(b); si = pl.pm25_to_aqi(s)
        out["leads"][f"+{h}d"] = {
            "baseline_pm25": round(b, 1), "sim_pm25": round(s, 1),
            "delta_pm25": round(s - b, 1),
            "baseline_aqi": round(bi[0], 0), "sim_aqi": round(si[0], 0),
            "baseline_cat": bi[1], "sim_cat": si[1],
        }
    return out


# ---------------------------------------------------------------- ENFORCER
def enforcement(slug: str) -> dict:
    """
    City-level action queue: priority = forecast_severity x attribution_share
    x actionability (doc03 §5.2, adapted to city grain since we have no
    site-level polygons in this build).
    """
    attr = attribution(slug, lead=1)
    if "error" in attr:
        return attr
    fc = pl.forecast_city(slug, models=pl.load_models())
    aqi1 = fc["leads"]["+1d"]["aqi"]
    severity = min(aqi1 / 400.0, 1.25)     # normalise (400 = Very Poor top)
    shares = {s["bucket"]: s["share"] for s in attr["source_shares"]}
    queue = []
    for b in SOURCE_BUCKETS:
        pr = severity * shares.get(b, 0) * ACTIONABILITY[b]
        queue.append({"bucket": b, "label": BUCKET_LABEL[b],
                      "attribution_share": round(shares.get(b, 0), 3),
                      "actionability": ACTIONABILITY[b],
                      "priority": round(pr, 4)})
    queue.sort(key=lambda x: -x["priority"])
    return {"city_slug": slug, "forecast_aqi_t1": aqi1, "severity": round(severity, 3),
            "queue": queue,
            "recommended": queue[0]["label"] if queue else None}


# ---------------------------------------------------------- SOURCE DRILL-DOWN
# real emitter sites per bucket, from OpenStreetMap (Overpass) + FIRMS fires.
# Clicking a bucket in the UI lists these; each has lat/lon to plot on the map
# and a verifiable link (the OSM element page / FIRMS fire map).
# NOTE: tags are chosen to be FAST on Overpass — node/way-light selectors only.
# ("motorway_junction" over a 30 km bbox routinely blows the 30 s Next proxy
# window, which the browser saw as "no sources available".)
_OSM_TAGS = {
    "industry": ['["landuse"="industrial"]', '["man_made"="works"]',
                 '["power"="plant"]'],
    # (building=construction was tried and dropped — too many matches, times out)
    "dust_construction": ['["landuse"="construction"]', '["landuse"="quarry"]'],
    "residential_waste": ['["landuse"="landfill"]', '["amenity"="waste_disposal"]',
                          '["amenity"="waste_transfer_station"]'],
    # traffic hotspots Overpass can answer fast: terminals & toll plazas
    # (amenity=fuel was tried and dropped — hundreds of matches over a 60 km
    # box push the query past the proxy window)
    "traffic": ['["amenity"="bus_station"]', '["barrier"="toll_booth"]'],
}
_SRC_CACHE = PROC / "cache" / "sources.json"
_SRC_CACHE_DAYS = 7          # OSM sites barely change; refresh weekly


def _osm_url(el: dict) -> str | None:
    """Link to the authoritative OpenStreetMap page for an element."""
    t, i = el.get("type"), el.get("id")
    return f"https://www.openstreetmap.org/{t}/{i}" if t and i else None


def _firms_url(lat: float, lon: float) -> str:
    """NASA FIRMS fire map centred on the detection (7-day window)."""
    return (f"https://firms.modaps.eosdis.nasa.gov/map/"
            f"#t:adv;d:7days;@{lon:.3f},{lat:.3f},10.0z")


def _haversine(lat1, lon1, lat2, lon2):
    import math
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1); dl = math.radians(lon2 - lon1)
    a = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2 * R * math.asin(math.sqrt(a))


def _city_latlon(slug):
    c = lib.load_cities()
    r = c[c["city_slug"] == slug]
    if r.empty:
        return None
    return float(r["lat"].iloc[0]), float(r["lon"].iloc[0]), str(r["city"].iloc[0])


def _fire_sites(slug: str, lat: float, lon: float, radius_km: float, limit: int) -> dict:
    """FIRMS detections near the city: live NRT file first (today's fires from
    live_update.py), archive as fallback — each with a FIRMS map link."""
    import glob
    frames = []
    live = lib.FIRMS_DIR.parent / "live_nrt.csv"
    if live.exists():
        try:
            frames.append(pd.read_csv(live, usecols=["latitude", "longitude", "acq_date", "frp"]))
        except Exception:  # noqa: BLE001
            pass
    f = next(iter(sorted(glob.glob(str(lib.FIRMS_DIR / "firms_viirs_snpp_sp_india_*.csv")))), None)
    if f:
        frames.append(pd.read_csv(f, usecols=["latitude", "longitude", "acq_date", "frp"]))
    sites = []
    if frames:
        fd = pd.concat(frames, ignore_index=True)
        fd["acq_date"] = pd.to_datetime(fd["acq_date"])
        recent = fd[fd["acq_date"] >= fd["acq_date"].max() - pd.Timedelta(days=30)]
        d = 0.4  # ~40km box prefilter
        near = recent[(recent.latitude.between(lat-d, lat+d)) & (recent.longitude.between(lon-d, lon+d))]
        near = near.drop_duplicates(subset=["latitude", "longitude", "acq_date"])
        for _, r in near.iterrows():
            dk = _haversine(lat, lon, r.latitude, r.longitude)
            if dk <= radius_km:
                sites.append({"name": f"Fire {r.acq_date.date()} (FRP {r.frp:.0f} MW)",
                              "lat": float(r.latitude), "lon": float(r.longitude),
                              "type": "fire", "dist_km": round(dk, 1),
                              "date": str(r.acq_date.date()), "named": True,
                              "url": _firms_url(float(r.latitude), float(r.longitude)),
                              "url_label": "NASA FIRMS map"})
        # freshest first, then strongest
        sites.sort(key=lambda s: (s["date"], _frp(s)), reverse=True)
    return {"city_slug": slug, "bucket": "biomass_fire",
            "source": "NASA FIRMS VIIRS (live + archive)",
            "count": len(sites), "sites": sites[:limit],
            "note": (None if sites else
                     "No satellite fire detections within "
                     f"{radius_km:.0f} km in the last 30 days — that itself is the "
                     "attribution answer: fires are not the local driver right now.")}


def city_sources(slug: str, bucket: str, limit: int = 15, radius_km: float = 30) -> dict:
    """Real emitter sites of `bucket` in/near the city (OSM via Overpass, or
    FIRMS fire detections for biomass_fire). Every site carries lat/lon (for the
    map) + a source URL (OSM page / FIRMS map). Cached on disk per (city,bucket)
    with a 7-day TTL; errors are never cached."""
    loc = _city_latlon(slug)
    if loc is None:
        return {"error": f"unknown city {slug}"}
    lat, lon, city = loc

    # biomass_fire -> real FIRMS detections near the city (no Overpass needed)
    if bucket == "biomass_fire":
        return _fire_sites(slug, lat, lon, radius_km, limit)

    tags = _OSM_TAGS.get(bucket)
    if not tags:
        return {"city_slug": slug, "bucket": bucket, "count": 0, "sites": [],
                "note": "diffuse/area source — no point sites"}

    cache = {}
    try:
        cache = json.loads(_SRC_CACHE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    ck = f"{slug}|{bucket}"
    hit = cache.get(ck)
    if hit and hit.get("count"):
        age_days = (pd.Timestamp.now() - pd.Timestamp(hit.get("_ts", "2000-01-01"))).days
        if age_days <= _SRC_CACHE_DAYS:
            return hit

    d = radius_km / 111.0
    bbox = f"{lat-d},{lon-d},{lat+d},{lon+d}"
    clauses = "".join(f"nwr{t}({bbox});" for t in tags)
    # timeout MUST stay under Next.js's ~30s proxy limit or the browser sees
    # ECONNRESET ("socket hang up") — 12s server-side, 13s/mirror, 2 mirrors
    query = f"[out:json][timeout:12];({clauses});out center {limit*3};"
    sites = []
    try:
        r = requests_post_overpass(query, per_mirror_timeout=13)
        seen = set()
        for el in r.get("elements", []):
            la = el.get("lat") or el.get("center", {}).get("lat")
            lo = el.get("lon") or el.get("center", {}).get("lon")
            if la is None:
                continue
            t = el.get("tags", {})
            nm = (t.get("name") or t.get("name:en") or t.get("operator")
                  or t.get("brand") or t.get("industrial"))
            if not nm:  # unnamed polygon -> descriptive fallback, not just a number
                kind = (t.get("landuse") or t.get("man_made") or t.get("amenity")
                        or t.get("power") or t.get("barrier") or bucket).replace("_", " ")
                nm = f"Unnamed {kind} area"
            key = (round(float(la), 3), round(float(lo), 3))
            if key in seen:   # dedupe node/way duplicates of the same site
                continue
            seen.add(key)
            sites.append({"name": nm, "lat": float(la), "lon": float(lo), "type": bucket,
                          "dist_km": round(_haversine(lat, lon, la, lo), 1),
                          "named": not nm.startswith("Unnamed"),
                          "url": _osm_url(el), "url_label": "OpenStreetMap"})
        # named sites first, then nearest
        sites.sort(key=lambda s: (not s["named"], s["dist_km"]))
        sites = sites[:limit]
    except Exception as e:  # noqa: BLE001
        # a stale cached success beats a live failure
        if hit and hit.get("count"):
            return hit
        return {"city_slug": slug, "bucket": bucket, "count": 0, "sites": [],
                "retryable": True,
                "error": f"OpenStreetMap lookup timed out ({type(e).__name__}) — "
                         "click Retry (result is cached once it succeeds)."}
    out = {"city_slug": slug, "bucket": bucket, "source": "OpenStreetMap (Overpass)",
           "count": len(sites), "sites": sites,
           "_ts": str(pd.Timestamp.now().date())}
    if not sites:
        out["note"] = (f"OpenStreetMap has no mapped {BUCKET_LABEL.get(bucket, bucket)} "
                       f"sites within {radius_km:.0f} km of {city} — the source is "
                       "diffuse here (many small emitters rather than large sites).")
    cache[ck] = out
    try:
        _SRC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _SRC_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return out


def _frp(site):
    import re
    m = re.search(r"FRP (\d+)", site.get("name", ""))
    return float(m.group(1)) if m else 0.0


def requests_post_overpass(query: str, per_mirror_timeout: int = 13,
                           deadline_s: float = 26.0) -> dict:
    """Try each mirror, then a second pass (rate-limits are transient), but
    never exceed `deadline_s` total — Next.js's proxy cuts us off at ~30 s."""
    import time as _time
    import requests
    mirrors = ("https://overpass-api.de/api/interpreter",
               "https://overpass.kumi.systems/api/interpreter")
    t0 = _time.monotonic()
    for url in mirrors * 2:
        left = deadline_s - (_time.monotonic() - t0)
        if left < 3:
            break
        try:
            r = requests.post(url, data={"data": query},
                              timeout=min(per_mirror_timeout, left),
                              headers={"User-Agent": "vayu-drishti/1.0"})
            if r.ok:
                return r.json()
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError("all Overpass mirrors failed")


# --------------------------------------------------- shared spatial helpers
def _idw(pts, lat, lon, power: float = 2.0):
    """Inverse-distance-weighted value at (lat,lon) from [(lat,lon,val), …].
    power=2 → 1/d² (sharp local influence); returns None if no points."""
    num = den = 0.0
    for (sla, slo, v) in pts:
        d2 = max((sla - lat) ** 2 + (slo - lon) ** 2, 1e-9)
        w = 1.0 / (d2 ** (power / 2.0))
        num += w * v
        den += w
    return (num / den) if den else None


def _ring_centroid(geom):
    """Rough centroid (mean of the largest ring's vertices) — good enough to
    interpolate a ward value; avoids a geopandas dependency."""
    if not geom:
        return None
    t = geom.get("type")
    ring = None
    if t == "Polygon" and geom.get("coordinates"):
        ring = geom["coordinates"][0]
    elif t == "MultiPolygon" and geom.get("coordinates"):
        rings = [r for poly in geom["coordinates"] for r in poly]
        ring = max(rings, key=len) if rings else None
    if not ring:
        return None
    xs = [c[0] for c in ring if len(c) >= 2]
    ys = [c[1] for c in ring if len(c) >= 2]
    if not xs:
        return None
    return (sum(ys) / len(ys), sum(xs) / len(xs))  # (lat, lon)


# name/number keys seen across the real ward GeoJSONs on disk (28 cities, many
# different schemas) — checked in priority order, name before bare number.
_WARD_NAME_KEYS = ("Ward_Name", "ward_name", "WARD_NAME", "Ward Name", "wardname",
                   "WardName", "KGISWardName", "Ward_name", "name", "Name", "NAME",
                   "ward_no", "Ward_No", "WARD_NO", "Ward No", "WARD", "Ward Num",
                   "Ward_Number", "wardnum", "WardNo", "KGISWardNo", "2011WardNumbers",
                   "no", "No", "ward", "Ward", "prabhag", "Zone_No")


def _ward_label(props: dict):
    for k in _WARD_NAME_KEYS:
        v = props.get(k)
        if v not in (None, ""):
            return str(v)
    return None


def ward_surface(slug: str, gj: dict, unit_label: str = "wards") -> dict:
    """Give each ward a REAL, differentiated AQI instead of one flat city value:
    IDW of the city's monitoring stations evaluated at each ward's centroid,
    then level-matched so the ward mean == the city's +1d forecast (pattern from
    stations, level from the model). Also extracts a ward name/number for labels
    and reports the AQI domain so the map can stretch its colour ramp."""
    st = station_points(slug)
    pts = [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0],
            f["properties"]["pm25"]) for f in st.get("features", [])
           if f["properties"].get("pm25") is not None]
    fc = pl.forecast_city(slug, models=pl.load_models())
    city_fc = fc["leads"]["+1d"]["pm25"] if "leads" in fc else None
    cat1 = fc["leads"]["+1d"]["aqi_category"] if "leads" in fc else "Unknown"

    feats = gj.get("features", [])
    raws = []
    for ft in feats:
        c = _ring_centroid(ft.get("geometry"))
        raws.append(_idw(pts, c[0], c[1]) if (pts and c) else city_fc)
    good = [v for v in raws if v is not None]
    scale = (city_fc / (sum(good) / len(good))) if (good and city_fc) else 1.0

    singular = ("Cluster" if "slum" in unit_label else
                "Zone" if "zone" in unit_label else "Ward")
    vmin = vmax = None
    for i, ft in enumerate(feats):
        p = ft.setdefault("properties", {})
        raw = _ward_label(p)
        # bare numbers / missing → prefix with the unit so labels read cleanly
        p["ward"] = (f"{singular} {raw}" if raw and raw.isdigit()
                     else raw or f"{singular} {i + 1}")
        p["city_slug"] = slug
        v = raws[i]
        if v is None:
            p["aqi"] = None
            p["aqi_category"] = "Unknown"
            continue
        v *= scale
        si = pl.aqi.sub_index("PM2.5", v)
        p["pm25"] = round(v, 1)
        p["aqi"] = round(si, 0) if si else None
        p["aqi_category"] = pl.aqi._bucket(si) if si else "Unknown"
        if si:
            vmin = si if vmin is None else min(vmin, si)
            vmax = si if vmax is None else max(vmax, si)
    gj["_city_forecast"] = {"pm25": round(city_fc, 1) if city_fc else None, "category": cat1}
    gj["_aqi_domain"] = [round(vmin) if vmin is not None else None,
                         round(vmax) if vmax is not None else None]
    gj["n_stations"] = len(pts)
    gj["unit_label"] = unit_label
    gj["method"] = (f"Per-{unit_label[:-1] if unit_label.endswith('s') else unit_label} "
                    "AQI = IDW of real monitoring stations at each polygon centroid, "
                    "level-matched to the city +1d forecast.")
    return gj


# ---------------------------------------------------------- 1-KM GRID
def grid_1km(slug: str, half_deg: float = 0.14) -> dict:
    """
    Real 1-km grid surface for a city (doc03 §4.4 mechanics, honestly scoped):
    ~1-km cells over the city; each cell's PM2.5 = IDW (inverse-distance²) of
    the REAL station recent values, scaled to today's city forecast level
    (grid mean == city +1d forecast, preserving observed intra-city pattern).
    Returns a GeoJSON FeatureCollection of cell polygons with pm25/aqi.
    """
    loc = _city_latlon(slug)
    if loc is None:
        return {"error": f"unknown city {slug}"}
    lat0, lon0, _ = loc
    st = station_points(slug)
    pts = [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0],
            f["properties"]["pm25"]) for f in st.get("features", [])
           if f["properties"].get("pm25") is not None]
    fc = pl.forecast_city(slug, models=pl.load_models())
    city_fc = fc["leads"]["+1d"]["pm25"] if "leads" in fc else None

    step = 0.009  # ≈ 1 km
    feats = []
    vals = []
    lat_edges = np.arange(lat0 - half_deg, lat0 + half_deg, step)
    lon_edges = np.arange(lon0 - half_deg, lon0 + half_deg, step)
    for la in lat_edges:
        for lo in lon_edges:
            cx, cy = la + step / 2, lo + step / 2
            if pts:
                num = den = 0.0
                for (sla, slo, v) in pts:
                    d2 = max((sla - cx) ** 2 + (slo - cy) ** 2, 1e-8)
                    w = 1.0 / d2
                    num += w * v; den += w
                val = num / den
            elif city_fc is not None:
                val = city_fc
            else:
                continue
            vals.append(val)
            feats.append({"type": "Feature",
                          "geometry": {"type": "Polygon", "coordinates": [[
                              [lo, la], [lo + step, la], [lo + step, la + step],
                              [lo, la + step], [lo, la]]]},
                          "properties": {"pm25_raw": round(float(val), 1)}})
    # scale grid so its mean matches the city +1d forecast (station pattern
    # gives the SHAPE; the model forecast gives the LEVEL for tomorrow)
    scale = 1.0
    if vals and city_fc:
        m = float(np.mean(vals))
        if m > 0:
            scale = city_fc / m
    vmin = vmax = None
    for f in feats:
        v = f["properties"]["pm25_raw"] * scale
        si = pl.aqi.sub_index("PM2.5", v)
        f["properties"]["pm25"] = round(v, 1)
        f["properties"]["aqi"] = round(si, 0) if si else None
        if si:
            vmin = si if vmin is None else min(vmin, si)
            vmax = si if vmax is None else max(vmax, si)
    return {"type": "FeatureCollection", "features": feats, "city_slug": slug,
            "n_cells": len(feats), "n_stations": len(pts),
            "_aqi_domain": [round(vmin) if vmin is not None else None,
                            round(vmax) if vmax is not None else None],
            "method": "IDW of real station values, scaled to the model's +1d city forecast",
            "note": ("Cells are ~1 km. Pattern = real stations (IDW); level = model "
                     "forecast. A per-cell trained model is the documented upgrade.")}


def station_points(slug: str) -> dict:
    """Real monitoring stations for a city (OpenAQ), each with its own recent
    median PM2.5/AQI — the honest intra-city distribution for the station level
    (state → city → station). Returns a GeoJSON FeatureCollection."""
    f = lib.OPENAQ_DIR / f"{slug}_openaq_days.parquet"
    if not f.exists():
        return {"type": "FeatureCollection", "features": [], "note": "no station data"}
    d = pd.read_parquet(f, columns=["location", "location_id", "lat", "lon",
                                    "parameter", "datetime_utc", "value"])
    d = d[(d["parameter"] == "pm25") & d["lat"].notna()].copy()
    if d.empty:
        return {"type": "FeatureCollection", "features": []}
    d["date"] = pd.to_datetime(d["datetime_utc"], utc=True)
    feats = []
    for (lid, name), g in d.groupby(["location_id", "location"]):
        g = g.sort_values("date")
        pm = g["value"].astype(float)
        p95 = pm.quantile(0.95)
        recent = pm.tail(21).clip(upper=p95)
        val = float(recent.median()) if len(recent) else float("nan")
        if not np.isfinite(val):
            continue
        si = pl.aqi.sub_index("PM2.5", val)
        feats.append({
            "type": "Feature",
            "geometry": {"type": "Point",
                         "coordinates": [float(g["lon"].iloc[-1]), float(g["lat"].iloc[-1])]},
            "properties": {"station": str(name), "location_id": int(lid),
                           "pm25": round(val, 1), "aqi": round(si, 0) if si else None,
                           "aqi_category": pl.aqi._bucket(si) if si else "Unknown"},
        })
    return {"type": "FeatureCollection", "features": feats, "city_slug": slug,
            "n_stations": len(feats)}


def inspector_route(slug: str, bucket: str, limit: int = 8) -> dict:
    """Greedy nearest-neighbour inspection route over the top sites, starting
    from the city centre — 'enforcement as logistics' (doc03 §3.2 #7)."""
    src = city_sources(slug, bucket, limit=limit)
    if src.get("error") or not src.get("sites"):
        return {"city_slug": slug, "bucket": bucket, "stops": [], "total_km": 0,
                "note": src.get("error", "no sites to route")}
    lat, lon, _ = _city_latlon(slug)
    pending = list(src["sites"]); route = []; cur = (lat, lon); total = 0.0
    while pending:
        nxt = min(pending, key=lambda s: _haversine(cur[0], cur[1], s["lat"], s["lon"]))
        total += _haversine(cur[0], cur[1], nxt["lat"], nxt["lon"])
        route.append(nxt); pending.remove(nxt); cur = (nxt["lat"], nxt["lon"])
    return {"city_slug": slug, "bucket": bucket, "n_stops": len(route),
            "total_km": round(total, 1), "start": {"lat": lat, "lon": lon},
            "stops": route}


# ---------------------------------------------------------------- ADVISOR
import hashlib
import json
import os

import requests

_CAT_RISK = {  # generic health guidance per CPCB category
    "Good": ("Air quality is good — enjoy normal outdoor activity.", "safe"),
    "Satisfactory": ("Air quality is acceptable; unusually sensitive people should watch for symptoms.", "safe"),
    "Moderate": ("Sensitive groups (asthma, heart or lung conditions, children, the elderly) should reduce prolonged or heavy outdoor exertion.", "caution"),
    "Poor": ("Everyone may begin to feel effects; sensitive groups should avoid outdoor exertion and wear an N95 mask outdoors.", "warn"),
    "Very Poor": ("Health warning: avoid outdoor activity, keep windows shut, and use an N95 mask and an air purifier indoors.", "warn"),
    "Severe": ("Health emergency: stay indoors, seal windows, run air purifiers, and seek medical advice if you have breathing difficulty.", "danger"),
}
# expanded persona set (label + persona-specific action line)
_PERSONA = {
    "citizen": ("For you and your family", "Check the forecast before planning outdoor time."),
    "children": ("For children", "Limit outdoor play on high-AQI days and keep the school informed."),
    "students": ("For students", "Prefer indoor study and exercise when the AQI is Poor or worse."),
    "elderly": ("For the elderly", "Avoid early-morning walks on high-AQI days and take medication as prescribed."),
    "pregnant": ("For pregnant women", "Reduce outdoor exposure and mention air quality at your next check-up."),
    "heart_patient": ("For heart patients", "Watch for chest tightness or breathlessness and keep medication handy."),
    "asthma_copd": ("For asthma / COPD patients", "Keep your inhaler accessible and start your action plan early if symptoms appear."),
    "outdoor_worker": ("For outdoor workers", "Schedule heavy work for cleaner hours; employers should provide N95 masks."),
    "athlete": ("For runners and athletes", "Move intense training indoors when the AQI is Poor or worse."),
    "commuter": ("For daily commuters", "Prefer closed windows with recirculation, and wear a mask in heavy traffic."),
    "traffic_police": ("For traffic police / street vendors", "Wear an N95 on duty and rotate to cleaner locations when possible."),
    "school": ("For your school", "Move assembly and PE indoors and keep inhalers accessible."),
}
# native category names so the whole card reads in one language
_CAT_NATIVE = {
    "hi": {"Good": "अच्छी", "Satisfactory": "संतोषजनक", "Moderate": "मध्यम",
           "Poor": "खराब", "Very Poor": "बहुत खराब", "Severe": "गंभीर"},
    "mr": {"Good": "चांगली", "Satisfactory": "समाधानकारक", "Moderate": "मध्यम",
           "Poor": "वाईट", "Very Poor": "अत्यंत वाईट", "Severe": "गंभीर"},
}
_LANG_NAME = {"en": "English", "hi": "Hindi", "mr": "Marathi", "ta": "Tamil",
              "bn": "Bengali", "te": "Telugu", "gu": "Gujarati", "kn": "Kannada",
              "pa": "Punjabi", "ur": "Urdu", "ml": "Malayalam", "or": "Odia"}

_TCACHE_PATH = PROC / "cache" / "translations.json"
_tcache = None


def _load_tcache() -> dict:
    global _tcache
    if _tcache is None:
        try:
            _tcache = json.loads(_TCACHE_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            _tcache = {}
    return _tcache


def _save_tcache() -> None:
    try:
        _TCACHE_PATH.write_text(json.dumps(_tcache, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def translate(text: str, lang: str) -> str:
    """
    Full-text translation via a FREE service — MyMemory (no API key, ~5k words/day
    anonymous; set MYMEMORY_EMAIL in .env for ~50k). Results are cached on disk so
    the same advisory isn't re-translated. Falls back to English on any failure.

    Alternatives you can swap in (documented in 11_FRONTEND_BACKEND_DB_PLAN):
      * LibreTranslate (self-host, unlimited)  — set LIBRETRANSLATE_URL in .env
      * AI4Bharat IndicTrans2 (local, best for Indian langs)
      * an LLM (Claude/Gemini) — richer phrasing; keep numbers verbatim
    """
    if lang == "en" or not text.strip():
        return text
    cache = _load_tcache()
    key = hashlib.md5(f"{lang}|{text}".encode()).hexdigest()
    if key in cache:
        return cache[key]
    out = text
    try:
        # optional self-hosted LibreTranslate first (unlimited, private)
        lt = os.environ.get("LIBRETRANSLATE_URL")
        if lt:
            r = requests.post(lt.rstrip("/") + "/translate",
                              json={"q": text, "source": "en", "target": lang, "format": "text"},
                              timeout=15)
            if r.ok:
                out = r.json().get("translatedText", text)
        else:
            params = {"q": text, "langpair": f"en|{lang}"}
            email = os.environ.get("MYMEMORY_EMAIL")
            if email:
                params["de"] = email
            r = requests.get("https://api.mymemory.translated.net/get", params=params, timeout=15)
            if r.ok:
                out = r.json().get("responseData", {}).get("translatedText", text) or text
    except Exception:  # noqa: BLE001
        out = text
    cache[key] = out
    _save_tcache()
    return out


def advisory(slug: str, lead: int = 1, persona: str = "citizen", lang: str = "en") -> dict:
    fc = pl.forecast_city(slug, models=pl.load_models())
    if "error" in fc:
        return fc
    leaf = fc["leads"][f"+{lead}d"]
    cat = leaf["aqi_category"]
    guidance, level = _CAT_RISK.get(cat, ("", "safe"))
    attr = attribution(slug, lead=lead)
    dom = attr.get("dominant_label", "mixed sources")
    city = lib_city_name(slug)
    plabel, padd = _PERSONA.get(persona, _PERSONA["citizen"])
    when = leaf.get("target_label", "the forecast day")

    # 1) build the full advisory in English with the REAL numbers
    headline_en = f"Air quality on {when}: {cat} (AQI about {int(leaf['aqi'])}) in {city}."
    body_en = f"{plabel}: {guidance} {padd} The main source right now is {dom}."

    # 2) translate the WHOLE card (headline + body) to the target language;
    #    numbers stay as digits, and we localise the category word too
    headline = translate(headline_en, lang)
    body = translate(body_en, lang)
    cat_native = _CAT_NATIVE.get(lang, {}).get(cat)
    if cat_native and cat in headline_en:
        headline = headline.replace(cat, cat_native)  # ensure category is localised

    return {"city_slug": slug, "lead_days": lead, "persona": persona, "lang": lang,
            "lang_name": _LANG_NAME.get(lang, lang), "target_label": when,
            "aqi": leaf["aqi"], "category": cat, "level": level,
            "headline": headline, "body": body, "dominant_source": dom,
            "english": {"headline": headline_en, "body": body_en}}


def lib_city_name(slug: str) -> str:
    try:
        c = lib.load_cities()
        row = c[c["city_slug"] == slug]
        return str(row["city"].iloc[0]) if len(row) else slug.title()
    except Exception:  # noqa: BLE001
        return slug.title()


if __name__ == "__main__":
    import json
    print("ATTRIBUTION:", json.dumps(attribution("delhi"), indent=2)[:600])
    print("WHATIF:", json.dumps(whatif("delhi", {"reduce_fires": 0.5, "improve_ventilation": 0.3}), indent=2)[:500])
    print("ENFORCEMENT:", json.dumps(enforcement("delhi"), indent=2)[:400])
    print("ADVISORY:", json.dumps(advisory("delhi", persona="school", lang="hi"), indent=2))
