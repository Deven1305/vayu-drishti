"""
ZERO-CREDENTIAL. ESA WorldCover 10 m (2021, v200) land-cover tiles for ALL
India cities. Computes the unique 3x3-degree tiles covering every city in
india_cities.csv (dedup -> ~25-35 land tiles, not ocean) and downloads them.

Resumable: skips tiles already on disk. Public AWS S3, no key.

Usage:
  python fetch_worldcover.py             # all tiles covering all cities
  python fetch_worldcover.py --tiers 1   # only tiles covering the 8 metros
"""

from __future__ import annotations

import argparse
import math

import requests

from dl_common import DATASETS, load_cities

OUT_DIR = DATASETS / "04_landuse_activity" / "worldcover"
BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map"


def tile_code(lat: float, lon: float) -> str:
    """3-degree grid lower-left corner code, e.g. 28.6,77.2 -> N27E075."""
    tlat = int(math.floor(lat / 3) * 3)
    tlon = int(math.floor(lon / 3) * 3)
    ns = "N" if tlat >= 0 else "S"
    ew = "E" if tlon >= 0 else "W"
    return f"{ns}{abs(tlat):02d}{ew}{abs(tlon):03d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", type=int, nargs="*", default=None)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cities = load_cities(tuple(args.tiers) if args.tiers else None)
    tiles = sorted({tile_code(r["lat"], r["lon"]) for _, r in cities.iterrows()})
    print(f"{len(cities)} cities -> {len(tiles)} unique tiles: {tiles}\n")

    ok = skip = fail = 0
    for t in tiles:
        fname = f"ESA_WorldCover_10m_2021_v200_{t}_Map.tif"
        out = OUT_DIR / fname
        if out.exists() and out.stat().st_size > 1000:
            skip += 1
            continue
        url = f"{BASE}/{fname}"
        try:
            r = requests.get(url, timeout=300)
            if r.status_code == 200:
                out.write_bytes(r.content)
                ok += 1
                print(f"  {t} -> {len(r.content)/1e6:.1f} MB")
            else:
                fail += 1
                print(f"  {t} -> HTTP {r.status_code} (tile may be all-ocean, skipping)")
        except requests.RequestException as e:
            fail += 1
            print(f"  {t} -> FAILED {e}")
    print(f"\nDone. downloaded={ok} skipped={skip} failed/ocean={fail}")


if __name__ == "__main__":
    main()
