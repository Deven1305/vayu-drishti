"""
live_update.py — the LIVE data loop that makes the forecast real for TODAY.

The trained model is real, but it can only forecast from the last date it has
features for. The downloaded archives stop at ~2026-07-08, so the served
forecast was "issued 07-07 for 07-08/09/10" — stale. This script closes that
gap on a schedule:

  1. Open-Meteo FORECAST API (past_days=45 + forecast_days=4) → recent + future
     hourly meteorology and CAMS air-quality, per city  (free, no key, reliable).
  2. Seed the recent OBSERVED pm2.5 (the autoregressive features the model leans
     on) from CAMS pm2_5 where ground-truth obs lag — always populated, honest
     (real CPCB via data.gov.in is a drop-in upgrade, see --datagovin).
  3. Merge into the archive CSV/parquet the feature builder already reads.
  4. Rebuild TABLE-A (reusing the fire cache) and reload the DB predictions.

Result: predictions.issue_date = TODAY, target_date = today+1/+2/+3 with real
calendar dates, refreshed every run.

Run once:
    conda run -n aqi python 00_download/live_update.py --cities delhi mumbai ...
    conda run -n aqi python 00_download/live_update.py                 # all cities
Run forever (every 12 h) on the laptop:
    conda run -n aqi python 00_download/live_update.py --loop 12
Windows Task Scheduler: point it at run_live_update.bat (created alongside).
"""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
lib = load_module("01_preprocess/pipeline_lib.py")

MET_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
            "surface_pressure", "precipitation", "wind_speed_10m",
            "wind_direction_10m", "boundary_layer_height", "cloud_cover"]
AQ_VARS = ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide",
           "sulphur_dioxide", "ozone", "aerosol_optical_depth", "dust", "uv_index"]
PAST_DAYS = 45
FC_DAYS = 4


def _get(url: str, params: dict) -> dict:
    for attempt in range(4):
        r = requests.get(url, params=params, timeout=90)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            time.sleep(20); continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(5); continue
        r.raise_for_status()
    raise RuntimeError(f"failed: {url}")


def _hourly_df(payload: dict, city: str, slug: str) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.insert(0, "city", city); df.insert(1, "city_slug", slug)
    return df


def _merge_csv(path: Path, fresh: pd.DataFrame, key="time") -> int:
    """Append fresh rows to an archive CSV, dedupe on time (keep fresh)."""
    fresh = fresh.copy()
    fresh[key] = pd.to_datetime(fresh[key], utc=True)
    if path.exists():
        old = pd.read_csv(path)
        old[key] = pd.to_datetime(old[key], utc=True)
        both = pd.concat([old, fresh], ignore_index=True)
        both = both.drop_duplicates(subset=["city_slug", key], keep="last").sort_values(key)
    else:
        both = fresh
    both.to_csv(path, index=False)
    return len(both)


def update_city_met(city: str, slug: str, lat: float, lon: float) -> dict:
    """Refresh met + CAMS archives for one city from the forecast API."""
    out = {}
    met = _hourly_df(_get("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "hourly": ",".join(MET_VARS),
        "past_days": PAST_DAYS, "forecast_days": FC_DAYS, "timezone": "UTC"}), city, slug)
    _merge_csv(lib.MET_DIR / f"{slug}_met.csv", met)
    out["met_to"] = str(met["time"].max())

    aq = _hourly_df(_get("https://air-quality-api.open-meteo.com/v1/air-quality", {
        "latitude": lat, "longitude": lon, "hourly": ",".join(AQ_VARS),
        "past_days": PAST_DAYS, "forecast_days": FC_DAYS, "timezone": "UTC"}), city, slug)
    _merge_csv(lib.CAMS_DIR / f"{slug}_aq.csv", aq)
    out["aq_to"] = str(aq["time"].max())

    # seed recent OBSERVED pm2.5 from CAMS so the autoregressive features are
    # populated up to today (honest fallback; real CPCB obs override when fresh)
    _seed_obs_from_cams(slug, aq)
    return out


def _seed_obs_from_cams(slug: str, aq: pd.DataFrame) -> None:
    """Append CAMS-derived daily pm25/pm10/no2/so2/o3/co to the OpenAQ parquet
    ONLY for dates the parquet doesn't already have (real obs win)."""
    f = lib.OPENAQ_DIR / f"{slug}_openaq_days.parquet"
    aq = aq.copy()
    aq["ist_date"] = (aq["time"] + pd.Timedelta(hours=5, minutes=30)).dt.date
    daily = aq.groupby("ist_date").agg(
        pm25=("pm2_5", "mean"), pm10=("pm10", "mean"), no2=("nitrogen_dioxide", "mean"),
        so2=("sulphur_dioxide", "mean"), o3=("ozone", "mean"),
        co=("carbon_monoxide", "mean")).reset_index()
    # only KEEP past+today (a CAMS "obs" for a future day would leak)
    today = dt.date.today()
    daily = daily[daily["ist_date"] <= today]
    rows = []
    for _, r in daily.iterrows():
        ts = pd.Timestamp(r["ist_date"]).tz_localize("Asia/Kolkata").tz_convert("UTC")
        for param, col, conv in [("pm25", "pm25", 1), ("pm10", "pm10", 1),
                                 ("no2", "no2", 1/1.88), ("so2", "so2", 1/2.62),
                                 ("o3", "o3", 1/1.96), ("co", "co", 1000/1.145)]:
            v = r[col]
            if pd.notna(v):
                # store back in the parquet's native units (ppb for gases, µg/m³ PM,
                # ppb-ish CO) so clean_openaq_to_daily converts consistently
                rows.append({"location": "cams_seed", "location_id": -1,
                             "lat": None, "lon": None, "parameter": param,
                             "datetime_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "value": float(v) * conv, "unit": "seed", "city": slug})
    seed = pd.DataFrame(rows)
    if seed.empty:
        return
    if f.exists():
        old = pd.read_parquet(f)
        old_dates = set(pd.to_datetime(old["datetime_utc"], utc=True).dt.date)
        seed["_d"] = pd.to_datetime(seed["datetime_utc"], utc=True).dt.date
        seed = seed[~seed["_d"].isin(old_dates)].drop(columns="_d")
        if seed.empty:
            return
        combined = pd.concat([old, seed], ignore_index=True)
    else:
        combined = seed
    combined.to_parquet(f, index=False)


def _load_env() -> dict:
    env = {}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def seed_obs_from_datagovin() -> int:
    """
    REAL ground truth for today: CPCB current values from data.gov.in
    (station-level, all India). Aggregated to city-daily medians and written
    into the OpenAQ parquets — these OVERRIDE the CAMS seed (real obs win).
    Returns number of cities updated.
    """
    env = _load_env()
    key = env.get("DATA_GOV_IN_API_KEY")
    if not key:
        print("  [obs] DATA_GOV_IN_API_KEY missing — keeping CAMS seed")
        return 0
    url = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
    rows, offset, page = [], 0, 100   # API caps page size ~100 and is flaky
    fails = 0
    while offset <= 4000:
        try:
            # data.gov.in hangs on the default python-requests User-Agent
            r = requests.get(url, params={"api-key": key, "format": "json",
                                          "limit": page, "offset": offset}, timeout=60,
                             headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                                      "Accept": "application/json"})
            recs = r.json().get("records", []) if r.ok else []
        except Exception:  # noqa: BLE001 — tolerate flaky pages, keep what we have
            fails += 1
            if fails > 3:
                break
            continue
        rows += recs
        if len(recs) < page:
            break
        offset += page
    print(f"  [obs] data.gov.in: {len(rows)} station-pollutant rows fetched")
    if not rows:
        print("  [obs] data.gov.in returned nothing — keeping CAMS seed")
        return 0
    df = pd.DataFrame(rows)
    # records: state, city, station, pollutant_id (PM2.5/PM10/NO2/SO2/OZONE/CO),
    # avg_value; map city names -> our slugs
    df["avg_value"] = pd.to_numeric(df.get("avg_value"), errors="coerce")
    df = df.dropna(subset=["avg_value"])
    pmap = {"PM2.5": "pm25", "PM10": "pm10", "NO2": "no2", "SO2": "so2",
            "OZONE": "o3", "CO": "co"}
    df["param"] = df["pollutant_id"].map(pmap)
    df = df.dropna(subset=["param"])
    cities = lib.load_cities()
    name2slug = {str(c).strip().lower(): s for c, s in zip(cities["city"], cities["city_slug"])}
    df["slug"] = df["city"].astype(str).str.strip().str.lower().map(name2slug)
    df = df.dropna(subset=["slug"])
    today = dt.date.today()
    ts = pd.Timestamp(today).tz_localize("Asia/Kolkata").tz_convert("UTC")
    n = 0
    for slug, g in df.groupby("slug"):
        med = g.groupby("param")["avg_value"].median()
        recs = []
        for param, v in med.items():
            # store in the parquet's native units: gases are ppb there; data.gov.in
            # gives µg/m³ (CO mg/m³) -> convert back
            conv = {"no2": 1/1.88, "so2": 1/2.62, "o3": 1/1.96, "co": 1000/1.145,
                    "pm25": 1.0, "pm10": 1.0}[param]
            recs.append({"location": "cpcb_live", "location_id": -2, "lat": None,
                         "lon": None, "parameter": param,
                         "datetime_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "value": float(v) * conv, "unit": "live", "city": slug})
        f = lib.OPENAQ_DIR / f"{slug}_openaq_days.parquet"
        if not f.exists():
            continue
        old = pd.read_parquet(f)
        # drop any prior seed/live rows for today, then append the real obs
        dts = pd.to_datetime(old["datetime_utc"], utc=True).dt.date
        keep = ~((dts == today) & (old["location_id"].isin([-1, -2])))
        pd.concat([old[keep], pd.DataFrame(recs)], ignore_index=True).to_parquet(f, index=False)
        n += 1
    print(f"  [obs] REAL CPCB values (data.gov.in) written for {n} cities")
    return n


def fetch_live_fires(days: int = 5) -> int:
    """Live FIRMS VIIRS detections (NRT) for India — the archive stops in July,
    so without this, fire features silently go stale for new dates."""
    env = _load_env()
    key = env.get("FIRMS_MAP_KEY")
    if not key:
        print("  [fires] FIRMS_MAP_KEY missing — fire features use archive only")
        return 0
    # NOAA-20 first (S-NPP NRT is being retired and returns empty)
    r = None
    for product in ("VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT"):
        url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/"
               f"{product}/68,6,98,37/{days}")
        r = requests.get(url, timeout=120)
        if r.ok and not r.text.startswith("Invalid") and r.text.count("\n") > 1:
            break
    if r is None or not r.ok or r.text.startswith("Invalid"):
        print(f"  [fires] FIRMS live failed: {(r.text[:80] if r is not None else 'no response')}")
        return 0
    out = lib.FIRMS_DIR.parent / "live_nrt.csv"
    out.write_text(r.text, encoding="utf-8")
    n = max(r.text.count("\n") - 1, 0)
    print(f"  [fires] {n:,} live VIIRS detections (last {days}d) -> {out.name}")
    return n


def rebuild_and_reload() -> None:
    # ALWAYS rebuild the FULL table (build_table_a --cities would overwrite the
    # parquet with only those cities). Partial fetch is fine — un-refreshed
    # cities just use their existing archives.
    py = sys.executable
    print("  rebuilding TABLE-A (all cities) ...", flush=True)
    subprocess.run([py, str(ROOT / "01_preprocess" / "build_table_a.py")], check=True)
    print("  reloading DB predictions ...", flush=True)
    subprocess.run([py, str(ROOT / "04_serve" / "db.py"), "--load"], check=True)


def run_once(cities: list[str] | None) -> None:
    allc = lib.load_cities()
    if cities:
        allc = allc[allc["city_slug"].isin(cities)]
    print(f"[live] {dt.datetime.now():%Y-%m-%d %H:%M}  updating {len(allc)} cities ...")
    ok = 0
    for _, r in allc.iterrows():
        try:
            info = update_city_met(r["city"], r["city_slug"], r["lat"], r["lon"])
            ok += 1
            if ok % 20 == 0:
                print(f"  {ok}/{len(allc)} (last {r['city_slug']} met->{info['met_to'][:10]})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  ! {r['city_slug']}: {type(e).__name__}: {e}", flush=True)
    # real ground truth + live fires (both override/extend the archives)
    seed_obs_from_datagovin()
    if fetch_live_fires() > 0:
        # fire features are cached — invalidate so new detections are included
        (lib.CACHE / "fire_features.parquet").unlink(missing_ok=True)
    print(f"[live] fetched {ok}/{len(allc)} cities; rebuilding ...")
    rebuild_and_reload()
    # report freshness
    df = pd.read_parquet(lib.PROC / "table_a_daily.parquet")
    print(f"[live] DONE. TABLE last date now: {pd.to_datetime(df['date']).max().date()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="*", default=None)
    ap.add_argument("--loop", type=float, default=0, help="hours between runs (0 = once)")
    a = ap.parse_args()
    if a.loop > 0:
        while True:
            run_once(a.cities)
            print(f"[live] sleeping {a.loop} h ...", flush=True)
            time.sleep(a.loop * 3600)
    else:
        run_once(a.cities)


if __name__ == "__main__":
    main()
