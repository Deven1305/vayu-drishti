"""
ZERO-CREDENTIAL. Administrative boundaries for all-India work:

  1. India STATE boundaries      (geohacker/india)      -> wards/../states
  2. India DISTRICT boundaries   (geohacker/india)      -> district-wise coverage
  3. India composite outline     (datameet/maps)
  4. City WARD boundaries        (datameet/Municipal_Spatial_Data) for every
     city folder that publishes a .geojson (auto-discovered via GitHub API)

District boundaries give the "district-wise" reporting unit the whole-India
build needs where city wards don't exist.

Usage:  python fetch_boundaries.py
"""

from __future__ import annotations

import requests

from dl_common import DATASETS

WARDS_DIR = DATASETS / "04_landuse_activity" / "wards"
ADMIN_DIR = DATASETS / "04_landuse_activity" / "admin_boundaries"

NATIONAL = {
    "india_states.geojson": "https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson",
    "india_districts.geojson": "https://raw.githubusercontent.com/geohacker/india/master/district/india_district.geojson",
    "india_composite.geojson": "https://raw.githubusercontent.com/datameet/maps/master/Country/india-composite.geojson",
}

GH_API = "https://api.github.com/repos/datameet/Municipal_Spatial_Data/contents"


def dl(url: str, out) -> bool:
    try:
        r = requests.get(url, timeout=120)
        if r.status_code == 200 and len(r.content) > 200:
            out.write_bytes(r.content)
            return True
        print(f"    HTTP {r.status_code}: {url}")
    except requests.RequestException as e:
        print(f"    FAILED {e}")
    return False


def fetch_national() -> None:
    ADMIN_DIR.mkdir(parents=True, exist_ok=True)
    print("National admin boundaries:")
    for name, url in NATIONAL.items():
        if dl(url, ADMIN_DIR / name):
            print(f"  {name}  ({(ADMIN_DIR / name).stat().st_size/1e6:.1f} MB)")


def fetch_city_wards() -> None:
    WARDS_DIR.mkdir(parents=True, exist_ok=True)
    print("\nCity ward boundaries (datameet Municipal_Spatial_Data):")
    try:
        top = requests.get(GH_API, timeout=60).json()
    except requests.RequestException as e:
        print(f"  could not list repo: {e}")
        return
    city_dirs = [it["name"] for it in top if it.get("type") == "dir" and it["name"] not in ("docs", "website")]
    for city in city_dirs:
        try:
            listing = requests.get(f"{GH_API}/{city}", timeout=60).json()
        except requests.RequestException:
            continue
        geojsons = [it for it in listing if it.get("name", "").lower().endswith(".geojson")]
        if not geojsons:
            continue
        # take the largest geojson (usually the ward polygons)
        pick = max(geojsons, key=lambda it: it.get("size", 0))
        out = WARDS_DIR / f"{city.lower()}_{pick['name']}"
        if out.exists():
            continue
        if dl(pick["download_url"], out):
            print(f"  {city}: {pick['name']}  ({out.stat().st_size/1e3:.0f} KB)")


def main() -> None:
    fetch_national()
    fetch_city_wards()
    print("\nDone. Boundaries under 04_landuse_activity/{admin_boundaries,wards}/")


if __name__ == "__main__":
    main()
