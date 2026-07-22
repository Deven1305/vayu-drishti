"""
api.py — FastAPI backend for VAYU-Drishti (production).

Data paths, one truth:
  * MODEL  — 04_serve/predict_lib (the exact code test_model.py validated)
  * AGENTS — 04_serve/agents      (SHAP attribution, what-if, enforcement, advisory)
  * DB     — 04_serve/db          (PostgreSQL: cities, observations, predictions)
  * FILES  — ward GeoJSON, test_report.json

Run:
    conda run -n aqi python -m uvicorn 04_serve.api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
pl = load_module("04_serve/predict_lib.py")
dbmod = load_module("04_serve/db.py")
agents = load_module("04_serve/agents.py")

app = FastAPI(title="VAYU-Drishti AQI API", version="3.0")

# CORS: '*' for dev; set ALLOWED_ORIGINS=comma,list in .env for production
_origins = os.environ.get("ALLOWED_ORIGINS", "*")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _origins == "*" else [o.strip() for o in _origins.split(",")],
    allow_methods=["*"], allow_headers=["*"],
)

_MODELS = None
_ENG = None
GEO_DIR = ROOT.parent / "datasets" / "04_landuse_activity"


def _models():
    global _MODELS
    if _MODELS is None:
        _MODELS = pl.load_models()
    return _MODELS


def _eng():
    global _ENG
    if _ENG is None:
        _ENG = dbmod.engine()
    return _ENG


# ------------------------------------------------------------------ meta ----
@app.get("/")
def health():
    return {"status": "ok", "service": "vayu-drishti", "version": "3.0",
            "leads_days": pl.LEADS}


@app.get("/cities")
def cities():
    """All cities with the robust recent AQI (precomputed in db.py — clips
    stuck-sensor faults against each city's own 95th percentile)."""
    with _eng().connect() as c:
        rows = c.execute(text("""
            SELECT ci.city_slug, ci.city, ci.state, ci.lat, ci.lon, ci.tier,
                   ci.recent_pm25 AS latest_pm25, ci.recent_aqi AS latest_aqi,
                   ci.recent_category AS latest_category
            FROM cities ci
            WHERE ci.city_slug IN (SELECT DISTINCT city_slug FROM observations)
              AND ci.recent_aqi IS NOT NULL
            ORDER BY ci.recent_aqi DESC NULLS LAST
        """)).mappings().all()
    return {"count": len(rows), "cities": [dict(r) for r in rows]}


@app.get("/forecast/{slug}")
def forecast(slug: str, date: str | None = None):
    res = pl.forecast_city(slug, issue_date=date, models=_models())
    if "error" in res:
        raise HTTPException(404, res["error"])
    return res


@app.get("/history/{slug}")
def history(slug: str, lead: int = Query(1, ge=1, le=3), days: int = Query(120, ge=7, le=1500)):
    with _eng().connect() as c:
        rows = c.execute(text("""
            SELECT p.target_date, p.pm25_p50 AS pred, p.pm25_p10 AS pred_lo,
                   p.pm25_p90 AS pred_hi, p.aqi_category AS pred_cat,
                   o.pm25 AS actual, o.aqi_category AS actual_cat
            FROM predictions p
            LEFT JOIN observations o
              ON o.city_slug = p.city_slug AND o.obs_date = p.target_date
            WHERE p.city_slug = :slug AND p.lead_days = :lead
            ORDER BY p.target_date DESC LIMIT :days
        """), {"slug": slug, "lead": lead, "days": days}).mappings().all()
    if not rows:
        raise HTTPException(404, f"no history for {slug}")
    data = [dict(r) for r in reversed(rows)]
    both = [(d["pred"], d["actual"]) for d in data if d["actual"] is not None]
    mae = round(sum(abs(p - a) for p, a in both) / len(both), 1) if both else None
    mape = (round(100 * sum(abs(p - a) / a for p, a in both if a and a > 1) /
                  max(sum(1 for _, a in both if a and a > 1), 1), 1) if both else None)
    return {"city_slug": slug, "lead_days": lead, "n": len(data),
            "n_matched": len(both), "mae_ugm3": mae, "mape_pct": mape, "series": data}


@app.get("/validation/{slug}")
def validation(slug: str):
    """Ground-truth validation for one city: per-lead backtest MAE/MAPE/corr on
    the stored prediction-vs-observation pairs, + the frozen 2026 test metrics.
    This is the '% error' panel — every number from real joins, nothing static.
    Always returns 200 with whatever layers are computable (the frontend shows
    per-layer availability instead of one blanket 'unavailable')."""
    import numpy as np
    out = {"city_slug": slug, "leads": {}}
    for lead in (1, 2, 3):
        try:
            h = history(slug, lead=lead, days=365)
        except HTTPException:
            continue
        pairs = [(d["pred"], d["actual"]) for d in h["series"] if d["actual"] is not None]
        if len(pairs) < 5:      # need a handful of matched days for stable stats
            continue
        p = np.array([x[0] for x in pairs], float)
        a = np.array([x[1] for x in pairs], float)
        pm, am = p.mean(), a.mean()
        denom = float(np.sqrt(((p - pm) ** 2).sum() * ((a - am) ** 2).sum()))
        corr = float(((p - pm) * (a - am)).sum() / denom) if denom > 0 else None
        within1 = None
        cats = [(d["pred_cat"], d["actual_cat"]) for d in h["series"]
                if d["actual_cat"] and d["pred_cat"]]
        if cats:
            order = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
            idx = {c: i for i, c in enumerate(order)}
            ok = [abs(idx.get(pc, -9) - idx.get(ac, 9)) <= 1 for pc, ac in cats]
            within1 = round(100.0 * sum(ok) / len(ok), 1)
        out["leads"][f"+{lead}d"] = {
            "n_days": len(pairs), "mae_ugm3": h["mae_ugm3"], "mape_pct": h["mape_pct"],
            "corr_r": round(corr, 3) if corr is not None else None,
            "category_within1_pct": within1,
            "mean_observed": round(float(am), 1), "mean_predicted": round(float(pm), 1),
        }
    if not out["leads"]:
        out["reason"] = ("Fewer than 5 days where a stored forecast and a later "
                         "ground-truth observation exist for this city — run the "
                         "live update for a few days to accumulate matched pairs.")
    try:
        m = metrics()
        out["test_2026"] = {f"+{l}d": {
            "r2": round(m["leads"][f"t{l}"]["point"]["r2"], 3),
            "skill_vs_persistence": round(m["leads"][f"t{l}"]["point"]["skill_vs_persistence"], 3),
            "category_within1": round(m["leads"][f"t{l}"]["category"]["within1_acc"], 3),
        } for l in (1, 2, 3)}
    except Exception:  # noqa: BLE001 — metrics file missing/old shape: skip layer
        pass
    out["note"] = ("Backtest = every stored forecast joined to the ground truth that later "
                   "occurred. Inventory (EDGAR) cross-check: run "
                   "03_evaluate/edgar_crosscheck.py to generate it (offline, heavy files).")
    return out


@app.get("/leaderboard")
def leaderboard(order: str = "worst"):
    with _eng().connect() as c:
        rows = c.execute(text("""
            SELECT ci.city_slug, ci.city, ci.state, ci.lat, ci.lon,
                   ci.recent_pm25 AS pm25, ci.recent_aqi AS aqi,
                   ci.recent_category AS aqi_category
            FROM cities ci
            WHERE ci.recent_aqi IS NOT NULL
              AND ci.city_slug IN (SELECT DISTINCT city_slug FROM observations)
        """)).mappings().all()
    data = sorted([dict(r) for r in rows], key=lambda r: (r["aqi"] or 0),
                  reverse=(order == "worst"))
    return {"count": len(data), "order": order, "cities": data}


@app.get("/metrics")
def metrics():
    p = ROOT / "outputs" / "test_report.json"
    if not p.exists():
        raise HTTPException(404, "run 03_evaluate/test_model.py first")
    return json.loads(p.read_text())


# --------------------------------------------------------------- agents -----
@app.get("/attribution/{slug}")
def attribution(slug: str, lead: int = Query(1, ge=1, le=3)):
    r = agents.attribution(slug, lead=lead)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/whatif/{slug}")
def whatif(slug: str,
           reduce_fires: float = 0.0, reduce_traffic: float = 0.0,
           reduce_industry: float = 0.0, reduce_dust: float = 0.0,
           improve_ventilation: float = 0.0):
    actions = {k: v for k, v in {
        "reduce_fires": reduce_fires, "reduce_traffic": reduce_traffic,
        "reduce_industry": reduce_industry, "reduce_dust": reduce_dust,
        "improve_ventilation": improve_ventilation}.items() if v}
    r = agents.whatif(slug, actions)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/enforcement/{slug}")
def enforcement(slug: str):
    r = agents.enforcement(slug)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/advisory/{slug}")
def advisory(slug: str, lead: int = Query(1, ge=1, le=3),
             persona: str = "citizen", lang: str = "en"):
    r = agents.advisory(slug, lead=lead, persona=persona, lang=lang)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/sources/{slug}/{bucket}")
def sources(slug: str, bucket: str):
    """Real emitter sites (OSM/FIRMS) for a source bucket — the drill-down when
    you click 'Industry' etc. in Attribution/Enforcement."""
    return agents.city_sources(slug, bucket)


@app.get("/route/{slug}/{bucket}")
def route(slug: str, bucket: str):
    """Greedy inspector route over the top sites of a bucket."""
    return agents.inspector_route(slug, bucket)


# ------------------------------------------------------------------ geo -----
@app.get("/geo/cities")
def geo_cities():
    lb = leaderboard()["cities"]
    feats = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
        "properties": {k: r[k] for k in ("city_slug", "city", "state", "pm25",
                                         "aqi", "aqi_category")},
    } for r in lb if r["lat"] is not None]
    return {"type": "FeatureCollection", "features": feats}


@app.get("/geo/grid/{slug}")
def geo_grid(slug: str):
    """~1-km grid surface: IDW of real station values, level-matched to the
    model's +1d forecast (doc03 §4.4)."""
    g = agents.grid_1km(slug)
    if "error" in g:
        raise HTTPException(404, g["error"])
    return g


@app.get("/geo/stations/{slug}")
def geo_stations(slug: str):
    """City's monitoring stations as GeoJSON points, each with its own recent
    AQI (the real intra-city distribution — state → city → station)."""
    return agents.station_points(slug)


@app.get("/geo/wards/{slug}")
def geo_wards(slug: str):
    """Ward polygons for a city, each tagged with a REAL per-ward AQI — IDW of
    the city's monitoring stations at the ward centroid, level-matched to the
    +1d forecast (wards now differentiate instead of sharing one flat value),
    plus a ward name/number for map labels."""
    import glob
    # some cities' ward files are named after the municipal body, not the slug
    _ALIASES = {"navi_mumbai": "nmmc", "pimpri_chinchwad": "pcmc", "pimpri": "pcmc",
                "bengaluru": "bangalore", "bangalore": "bangalore"}
    tokens = {slug, slug.title(), slug.capitalize()}
    if slug in _ALIASES:
        tokens.add(_ALIASES[slug])
    hits = []
    for tok in tokens:
        hits += glob.glob(str(GEO_DIR / "wards" / f"*{tok}*"))
    hits = sorted(set(hits))
    if not hits:
        raise HTTPException(404, f"no ward geojson for {slug}")
    # prefer a real administrative "ward" file over slum/region files that also
    # happen to match the city name (e.g. mumbai only has slum-cluster polygons)
    ward_files = [h for h in hits if "ward" in Path(h).name.lower()]
    chosen = ward_files[0] if ward_files else hits[0]
    name = Path(chosen).name.lower()
    unit = ("electoral wards" if "electoral" in name
            else "wards" if "ward" in name
            else "slum clusters" if "slum" in name
            else "zones" if "zone" in name
            else "regions" if ("mmr" in name or "region" in name)
            else "areas")
    gj = json.loads(Path(chosen).read_text(encoding="utf-8"))
    return agents.ward_surface(slug, gj, unit_label=unit)


# ------------------------------------------------------------ live refresh --
# One-click "fetch new data now" from the dashboard: runs 00_download/
# live_update.py (weather+forecast -> CAMS -> real CPCB -> live fires ->
# rebuild TABLE-A -> re-predict -> reload DB) as a background subprocess.
# Single-flight: only one refresh can run at a time.
_REFRESH = {"running": False, "started": None, "finished": None,
            "ok": None, "log": "", "scope": None}
_REFRESH_LOCK = threading.Lock()
_REFRESH_LOG = ROOT / "outputs" / "live_update_api.log"


def _run_refresh(cities: list[str] | None) -> None:
    cmd = [sys.executable, str(ROOT / "00_download" / "live_update.py")]
    if cities:
        cmd += ["--cities", *cities]
    ok = False
    try:
        with open(_REFRESH_LOG, "w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                  cwd=str(ROOT), timeout=3600)
        ok = proc.returncode == 0
    except Exception as e:  # noqa: BLE001
        with open(_REFRESH_LOG, "a", encoding="utf-8") as fh:
            fh.write(f"\n[api] refresh crashed: {type(e).__name__}: {e}\n")
    finally:
        # serve the NEW data: drop every in-process cache of the old table
        try:
            agents._table.cache_clear()
            agents._explainer.cache_clear()
        except Exception:  # noqa: BLE001
            pass
        with _REFRESH_LOCK:
            _REFRESH.update(running=False, ok=ok,
                            finished=datetime.now().isoformat(timespec="seconds"))


@app.post("/admin/refresh")
def admin_refresh(cities: str | None = Query(
        None, description="comma-separated city slugs; empty = all 121 cities")):
    """Kick off the live data pipeline in the background. Returns immediately;
    poll /admin/refresh/status. City-scoped refresh (~1 min) fetches met/CAMS
    for those cities only, then rebuilds the full table + DB either way."""
    with _REFRESH_LOCK:
        if _REFRESH["running"]:
            return {"started": False, "reason": "a refresh is already running",
                    "status": _refresh_status_unlocked()}
        clist = [c.strip() for c in cities.split(",") if c.strip()] if cities else None
        _REFRESH.update(running=True, ok=None, finished=None,
                        scope=clist or "all",
                        started=datetime.now().isoformat(timespec="seconds"))
    threading.Thread(target=_run_refresh, args=(clist,), daemon=True).start()
    return {"started": True, "scope": clist or "all",
            "note": ("city-scoped fetch + full table rebuild + DB reload; "
                     "expect ~1-3 min for one city, ~10-20 min for all cities")}


def _refresh_status_unlocked() -> dict:
    tail = ""
    try:
        tail = _REFRESH_LOG.read_text(encoding="utf-8", errors="replace")[-1500:]
    except Exception:  # noqa: BLE001
        pass
    return {"running": _REFRESH["running"], "ok": _REFRESH["ok"],
            "scope": _REFRESH["scope"], "started": _REFRESH["started"],
            "finished": _REFRESH["finished"], "log_tail": tail}


@app.get("/admin/refresh/status")
def admin_refresh_status():
    with _REFRESH_LOCK:
        return _refresh_status_unlocked()


@app.get("/freshness")
def freshness():
    """When was the feature table last extended? Drives the dashboard's
    'data as of' chip next to the Live fetch button."""
    import pandas as pd
    p = ROOT / "data" / "processed" / "table_a_daily.parquet"
    if not p.exists():
        raise HTTPException(404, "feature table missing — run the pipeline")
    df = pd.read_parquet(p, columns=["date"])
    last = pd.to_datetime(df["date"]).max()
    age = (pd.Timestamp.now().normalize() - last.normalize()).days
    return {"table_last_date": str(last.date()), "age_days": int(age),
            "is_live": bool(age <= 1),
            "file_modified": datetime.fromtimestamp(p.stat().st_mtime)
                                     .isoformat(timespec="seconds")}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
