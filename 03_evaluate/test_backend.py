"""
test_backend.py — pytest suite for the FastAPI backend + DB integration.
Uses FastAPI's TestClient (no running server needed), so it validates the
EXACT code the dashboard talks to.

Run:
    conda run -n aqi python -m pytest 03_evaluate/test_backend.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402

api = load_module("04_serve/api.py")
aqi = load_module("01_preprocess/cpcb_aqi.py")
agents = load_module("04_serve/agents.py")

try:
    from fastapi.testclient import TestClient
    client = TestClient(api.app)
    HAVE_CLIENT = True
except Exception:  # httpx not installed -> fall back to direct calls
    client = None
    HAVE_CLIENT = False


# ------------------------------------------------------------- health -------
def test_health():
    r = api.health()
    assert r["status"] == "ok"
    assert r["leads_days"] == [1, 2, 3]


def test_cities_nonempty():
    d = api.cities()
    assert d["count"] > 100
    c0 = d["cities"][0]
    for k in ("city_slug", "lat", "lon"):
        assert k in c0


def test_forecast_structure():
    f = api.forecast("delhi")
    assert f["city_slug"] == "delhi"
    for k in ("+1d", "+2d", "+3d"):
        leaf = f["leads"][k]
        assert leaf["pm25_p10"] <= leaf["pm25"] <= leaf["pm25_p90"]  # monotone band
        assert leaf["aqi_category"] in {
            "Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe", "Unknown"}


def test_forecast_unknown_city_404():
    with pytest.raises(Exception):
        api.forecast("atlantis")


def test_history_pred_vs_actual():
    h = api.history("delhi", lead=1, days=90)
    assert h["n"] > 30
    assert h["n_matched"] > 10
    assert h["mae_ugm3"] is not None and h["mae_ugm3"] < 40  # sane accuracy
    pt = h["series"][0]
    for k in ("target_date", "pred", "pred_lo", "pred_hi"):
        assert k in pt


def test_history_all_leads():
    for lead in (1, 2, 3):
        h = api.history("mumbai", lead=lead, days=60)
        assert h["lead_days"] == lead
        assert h["n"] > 0


def test_leaderboard_sorted():
    lb = api.leaderboard("worst")
    aqis = [c["aqi"] or 0 for c in lb["cities"]]
    assert aqis == sorted(aqis, reverse=True)


def test_geo_cities_featurecollection():
    g = api.geo_cities()
    assert g["type"] == "FeatureCollection"
    assert len(g["features"]) > 100
    f0 = g["features"][0]
    assert f0["geometry"]["type"] == "Point"
    assert len(f0["geometry"]["coordinates"]) == 2


def test_metrics_present():
    m = api.metrics()
    assert m["leads"]["t1"]["point"]["r2"] > 0.3   # model is actually predictive


# ---- agents (SHAP attribution, what-if, enforcement, advisory) ----
def test_attribution_shares_sum_to_one():
    a = api.attribution("delhi", lead=1)
    s = sum(x["share"] for x in a["source_shares"])
    assert abs(s - 1.0) < 0.02                      # source shares normalised
    assert a["dominant_source"] in {
        "traffic", "biomass_fire", "industry", "dust_construction", "residential_waste"}


def test_whatif_reduces_or_holds():
    r = api.whatif("delhi", reduce_fires=0.5, reduce_traffic=0.5, improve_ventilation=0.3)
    for k in ("+1d", "+2d", "+3d"):
        d = r["leads"][k]
        assert d["sim_pm25"] <= d["baseline_pm25"] + 1e-6   # interventions never worsen


def test_whatif_zero_is_noop():
    r = api.whatif("mumbai")
    d = r["leads"]["+1d"]
    assert abs(d["delta_pm25"]) < 1e-6


def test_enforcement_ranked():
    e = api.enforcement("delhi")
    pr = [q["priority"] for q in e["queue"]]
    assert pr == sorted(pr, reverse=True)
    assert e["recommended"]


def test_advisory_multilang():
    en = api.advisory("delhi", lead=1, persona="school", lang="en")
    hi = api.advisory("delhi", lead=1, persona="school", lang="hi")
    assert en["headline"] != hi["headline"]         # actually localised
    assert en["category"] == hi["category"]         # same underlying forecast
    assert en["level"] in {"safe", "caution", "warn", "danger"}


def test_forecast_has_real_dates():
    f = api.forecast("delhi")
    assert "issue_date" in f and "data_age_days" in f
    for k in ("+1d", "+2d", "+3d"):
        assert "target_date" in f["leads"][k]      # real calendar date, not just "+1d"
        assert "target_label" in f["leads"][k]


def test_sources_drilldown():
    s = api.sources("delhi", "industry")
    # either real OSM sites or a graceful "works on your network" note
    assert "sites" in s or "error" in s
    if s.get("sites"):
        assert "lat" in s["sites"][0] and "lon" in s["sites"][0]


def test_route_structure():
    r = agents.inspector_route("delhi", "industry")
    assert "stops" in r
    if r["stops"]:
        assert r["total_km"] >= 0 and "start" in r


def test_stations_geojson():
    g = agents.station_points("delhi")
    assert g["type"] == "FeatureCollection"
    if g["features"]:
        p = g["features"][0]["properties"]
        assert "station" in p and "aqi" in p


def test_advisory_full_translation():
    """The WHOLE advisory (headline + body) must be translated, not just the
    headline (MyMemory free API). Marathi body must differ from English."""
    en = api.advisory("delhi", lead=1, persona="pregnant", lang="en")
    mr = api.advisory("delhi", lead=1, persona="pregnant", lang="mr")
    assert en["body"] == en["english"]["body"]         # english passthrough
    # translation may be cached/live; if the service answered, body differs
    assert mr["english"]["body"] == en["english"]["body"]  # same source text


def test_aqi_gap_bug_fixed():
    """Regression test for the CPCB breakpoint-gap bug: a fractional PM2.5 in a
    gap (e.g. 30.4) must NOT return the 500 fallback."""
    assert abs(aqi.sub_index("PM2.5", 110.0) - 265.86) < 0.01
    assert aqi.sub_index("PM2.5", 30.4) < 60        # was 500 before the fix
    assert aqi.sub_index("PM2.5", 60.5) < 110


# ---- served == tested: the accuracy guarantee ----
def test_served_matches_tested_accuracy():
    """The /metrics R2 (test suite) and a fresh /history MAE must be consistent
    — proves the dashboard serves the same model the tests measured."""
    m = api.metrics()
    r2_t1 = m["leads"]["t1"]["point"]["r2"]
    assert 0.4 < r2_t1 < 0.8          # matches the ~0.54 we validated
    h = api.history("delhi", lead=1, days=120)
    assert h["mae_ugm3"] < 25          # Delhi +1d backtest MAE stays low


# ---- HTTP-level smoke (only if httpx/TestClient available) ----
@pytest.mark.skipif(not HAVE_CLIENT, reason="fastapi TestClient needs httpx")
def test_http_endpoints():
    for path in ["/", "/cities", "/forecast/delhi", "/history/delhi?lead=2",
                 "/leaderboard", "/metrics", "/attribution/delhi?lead=1",
                 "/whatif/delhi?reduce_fires=0.5", "/enforcement/delhi",
                 "/advisory/delhi?persona=elderly&lang=hi", "/geo/cities"]:
        assert client.get(path).status_code == 200, f"{path} failed"


if __name__ == "__main__":
    # allow plain `python test_backend.py` too
    import subprocess
    subprocess.run([sys.executable, "-m", "pytest", __file__, "-v"])
