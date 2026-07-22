"""
CREDENTIAL-GATED (OPENAQ_API_KEY). Bulk pull of the CPCB/CAAQMS ground-truth
network via OpenAQ v3 for ALL India cities in india_cities.csv.

OpenAQ relays the same official CAAQMS sensors CPCB operates -> THIS is the real
ground-truth target variable (train on this; the Open-Meteo CAMS AQ is only a
modelled stand-in / feature).

Design that makes 138 cities feasible under OpenAQ's 60-requests/minute cap:
  * daily aggregates by default (`/days`) -> ~15x fewer calls than hourly, and
    daily is the correct target resolution for a daily ward-AQI forecast
    (use --resolution hours for the metros later if you want diurnal data).
  * skip DEAD stations: filter locations by datetimeLast >= --start using the
    single /locations response (no per-sensor probe needed).
  * cap stations per city (--max-stations, default 30) -> good spatial coverage
    without pulling every historical duplicate sensor.
  * a global ~55/min throttle + 429 wait so the run never trips the cap.
  * resumable: one parquet per city, existing cities skipped.

Setup:  put OPENAQ_API_KEY in .env
Usage:  python fetch_openaq.py --tiers 1              # metros first (verify)
        python fetch_openaq.py                        # all 138 cities (background)
        python fetch_openaq.py --resolution hours --tiers 1   # hourly for metros
"""

from __future__ import annotations

import argparse
import time

import pandas as pd
import requests

from dl_common import DATASETS, load_cities, load_env, require

OUT_DIR = DATASETS / "01_ground_truth" / "openaq"
BASE = "https://api.openaq.org/v3"
WANTED = {"pm25", "pm10", "no2", "so2", "o3", "co"}

# --- global rate limiter: stay comfortably under 60 req/min -------------------
_MIN_INTERVAL = 60.0 / 55.0     # ~1.09 s between requests
_last_call = [0.0]


def _throttled_get(url: str, key: str, params: dict | None = None) -> dict:
    for attempt in range(6):
        gap = time.time() - _last_call[0]
        if gap < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - gap)
        r = requests.get(url, headers={"X-API-Key": key}, params=params, timeout=60)
        _last_call[0] = time.time()
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429:
            reset = int(r.headers.get("X-Ratelimit-Reset", "60"))
            print(f"    429 rate-limited; sleeping {reset+2}s", flush=True)
            time.sleep(reset + 2)
            continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
    raise RuntimeError(f"failed after retries: {url}")


def _last(loc: dict) -> str:
    dl = loc.get("datetimeLast")
    return (dl.get("utc", "") if isinstance(dl, dict) else dl) or ""


def city_active_locations(key: str, lat: float, lon: float, start: str,
                          max_stations: int) -> list[dict]:
    js = _throttled_get(f"{BASE}/locations", key, {
        "coordinates": f"{lat},{lon}", "radius": 25000, "limit": 1000,
    })
    locs = [l for l in js.get("results", []) if _last(l) >= start]  # skip dead
    locs.sort(key=_last, reverse=True)                              # most-recent first
    return locs[:max_stations]


def sensor_series(key: str, sensor_id: int, resolution: str,
                  start: str, end: str) -> list[dict]:
    rows, page = [], 1
    endpoint = "days" if resolution == "days" else "hours"
    while True:
        js = _throttled_get(f"{BASE}/sensors/{sensor_id}/{endpoint}", key, {
            "date_from": f"{start}T00:00:00Z", "date_to": f"{end}T00:00:00Z",
            "limit": 1000, "page": page,
        })
        res = js.get("results", [])
        rows += res
        if len(res) < 1000:
            break
        page += 1
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=int, nargs="*", default=None)
    ap.add_argument("--resolution", choices=["days", "hours"], default="days")
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--max-stations", type=int, default=30)
    args = ap.parse_args()

    env = load_env()
    key = require(env, "OPENAQ_API_KEY")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp.now("UTC").strftime("%Y-%m-%d")
    cities = load_cities(tuple(args.tiers) if args.tiers else None)
    print(f"{len(cities)} cities | resolution={args.resolution} | "
          f"{args.start}->{end} | max {args.max_stations} stations/city\n", flush=True)

    for _, c in cities.iterrows():
        slug = c["city_slug"]
        out = OUT_DIR / f"{slug}_openaq_{args.resolution}.parquet"
        if out.exists():
            print(f"[{slug}] done, skip", flush=True)
            continue
        try:
            locs = city_active_locations(key, c["lat"], c["lon"], args.start, args.max_stations)
            frames = []
            for loc in locs:
                for sensor in loc.get("sensors", []):
                    param = sensor.get("parameter", {}).get("name", "")
                    if param not in WANTED:
                        continue
                    for h in sensor_series(key, sensor["id"], args.resolution, args.start, end):
                        frames.append({
                            "location": loc.get("name"),
                            "location_id": loc.get("id"),
                            "lat": loc.get("coordinates", {}).get("latitude"),
                            "lon": loc.get("coordinates", {}).get("longitude"),
                            "parameter": param,
                            "datetime_utc": h.get("period", {}).get("datetimeFrom", {}).get("utc"),
                            "value": h.get("value"),
                            "unit": sensor.get("parameter", {}).get("units"),
                        })
            if frames:
                df = pd.DataFrame(frames)
                df["city"] = c["city"]
                df.to_parquet(out, index=False)
                print(f"[{slug}] {len(df):,} rows, {df['location_id'].nunique()} stations, "
                      f"{df['parameter'].nunique()} params -> {out.name}", flush=True)
            else:
                print(f"[{slug}] no active OpenAQ stations in 25km since {args.start}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{slug}] FAILED: {e}", flush=True)

    print("\nDone. CPCB/CAAQMS ground truth under 01_ground_truth/openaq/", flush=True)


if __name__ == "__main__":
    main()
