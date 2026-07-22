"""
ZERO-CREDENTIAL. Bulk Open-Meteo downloader for ALL India cities.

Three products, per city (from datasets/00_reference/india_cities.csv):
  1. meteorology archive   (ERA5-based)  2020-01-01 -> today   [real values back to 1940]
  2. air-quality archive    (CAMS-based)  2022-08-01 -> today   [source starts ~2022-08]
  3. 72h forecast met       (GFS/ICON/IFS blend)                [live snapshot]

Meteorology fields mirror the ERA5 feature list (BLH, wind, RH, pressure,
precip...) so this is a drop-in stand-in until the credentialed ERA5 pull lands.
Air-quality fields are CAMS-based -> used as regional-background feature +
published-model baseline (NOT ground truth; that's CPCB, needs your key).

Resumable: skips a (city, product) whose CSV already exists unless --force.
Rate-friendly: small sleep between calls; retries with backoff on 429/5xx.

Usage:
  python fetch_openmeteo_bulk.py                # all cities, all products
  python fetch_openmeteo_bulk.py --tiers 1      # just the 8 metros
  python fetch_openmeteo_bulk.py --only forecast
  python fetch_openmeteo_bulk.py --force        # re-download even if present
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from dl_common import AQ_START, DATASETS, MET_START, load_cities, today_str

MET_DIR = DATASETS / "03_meteorology" / "open_meteo" / "archive_met"
AQ_DIR = DATASETS / "03_meteorology" / "open_meteo" / "archive_air_quality"
FC_DIR = DATASETS / "03_meteorology" / "open_meteo" / "forecast"

MET_VARS = [
    "temperature_2m", "relative_humidity_2m", "dew_point_2m", "surface_pressure",
    "precipitation", "wind_speed_10m", "wind_direction_10m",
    "boundary_layer_height", "cloud_cover",
]
AQ_VARS = [
    "pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide",
    "ozone", "aerosol_optical_depth", "dust", "uv_index",
]


def _sleep_until_next_hour() -> None:
    """Open-Meteo free quota is per-clock-hour; wait until it resets (+90s)."""
    now = dt.datetime.now()
    nxt = (now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1))
    secs = (nxt - now).total_seconds() + 90
    print(f"    [hourly quota hit] sleeping {secs/60:.1f} min until {nxt:%H:%M} reset ...", flush=True)
    time.sleep(secs)


def _get(url: str, params: dict, transient_retries: int = 3) -> dict:
    """GET with (a) short backoff on transient 5xx, (b) long wait-until-reset
    when Open-Meteo's HOURLY request cap is hit (so the whole run survives the
    cap and finishes across multiple hourly windows unattended). Hourly-limit
    waits loop indefinitely and do NOT consume the transient-retry budget."""
    transient = 0
    hourly_waits = 0
    while True:
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            reason = ""
            try:
                reason = r.json().get("reason", "")
            except Exception:  # noqa: BLE001
                pass
            if "hour" in reason.lower() or "daily" in reason.lower():
                hourly_waits += 1
                if hourly_waits > 12:  # ~half a day of waiting -> give up
                    raise RuntimeError("hourly quota never cleared after 12 waits")
                _sleep_until_next_hour()
                continue
            time.sleep(10)
            transient += 1
        elif r.status_code in (500, 502, 503, 504):
            time.sleep(5)
            transient += 1
        else:
            r.raise_for_status()
        if transient > transient_retries:
            raise RuntimeError(f"failed after {transient} transient retries: {url}")


def _to_df(payload: dict, city: str, slug: str) -> pd.DataFrame:
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.insert(0, "city", city)
    df.insert(1, "city_slug", slug)
    return df


def fetch_archive(kind: str, city: str, slug: str, lat: float, lon: float) -> pd.DataFrame:
    if kind == "met":
        url, vars_, start = "https://archive-api.open-meteo.com/v1/archive", MET_VARS, MET_START
    else:
        url, vars_, start = "https://air-quality-api.open-meteo.com/v1/air-quality", AQ_VARS, AQ_START
    payload = _get(url, {
        "latitude": lat, "longitude": lon, "start_date": start,
        "end_date": today_str(), "hourly": ",".join(vars_), "timezone": "UTC",
    })
    return _to_df(payload, city, slug)


def fetch_forecast(city: str, slug: str, lat: float, lon: float) -> pd.DataFrame:
    payload = _get("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "hourly": ",".join(MET_VARS),
        "forecast_days": 3, "timezone": "UTC",
    })
    return _to_df(payload, city, slug)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=int, nargs="*", default=None)
    ap.add_argument("--only", choices=["met", "aq", "forecast"], default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    for d in (MET_DIR, AQ_DIR, FC_DIR):
        d.mkdir(parents=True, exist_ok=True)

    cities = load_cities(tuple(args.tiers) if args.tiers else None)
    products = [args.only] if args.only else ["met", "aq", "forecast"]
    print(f"{len(cities)} cities x products {products}\n")

    counts = {"met": 0, "aq": 0, "forecast": 0, "skipped": 0, "failed": 0}
    for _, row in cities.iterrows():
        city, slug, lat, lon = row["city"], row["city_slug"], row["lat"], row["lon"]
        try:
            if "met" in products:
                out = MET_DIR / f"{slug}_met.csv"  # date-independent -> resumable across day rollovers
                if out.exists() and not args.force:
                    counts["skipped"] += 1
                else:
                    fetch_archive("met", city, slug, lat, lon).to_csv(out, index=False)
                    counts["met"] += 1
                    print(f"[{slug}] met -> {out.name}", flush=True)
                    time.sleep(0.8)
            if "aq" in products:
                out = AQ_DIR / f"{slug}_aq.csv"  # date-independent -> resumable across day rollovers
                if out.exists() and not args.force:
                    counts["skipped"] += 1
                else:
                    fetch_archive("aq", city, slug, lat, lon).to_csv(out, index=False)
                    counts["aq"] += 1
                    print(f"[{slug}] aq  -> {out.name}")
                    time.sleep(0.8)
            if "forecast" in products:
                out = FC_DIR / f"{slug}_forecast_latest.csv"
                fetch_forecast(city, slug, lat, lon).to_csv(out, index=False)
                counts["forecast"] += 1
                time.sleep(0.5)
        except Exception as e:  # noqa: BLE001
            counts["failed"] += 1
            print(f"[{slug}] FAILED: {e}")

    print(f"\nDone. {counts}")


if __name__ == "__main__":
    main()
