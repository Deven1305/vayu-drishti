"""
ONE-COMMAND ORCHESTRATOR for the whole datasets/ folder.

Runs, in order:
  A) reference build   : india_cities.csv, calendar features           (instant)
  B) zero-credential   : Open-Meteo, FIRMS live, GFS, WorldCover,
                         boundaries, EDGAR, (optionally OSM pbf, DLR)   (no keys)
  C) credential-gated  : OpenAQ, FIRMS archive, GEE, ERA5, data.gov.in,
                         MERRA-2 — each runs ONLY if its key is set in .env,
                         otherwise it's skipped with a clear note.

Everything is resumable: re-running skips what's already downloaded.

Usage:
  python download_all.py                 # everything available now
  python download_all.py --skip-heavy    # skip OSM pbf (1.7GB) and DLR loop
  python download_all.py --tiers 1       # restrict point pulls to the 8 metros
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from dl_common import ENV_PATH, load_env

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(script: str, *args: str, optional: bool = False) -> None:
    cmd = [PY, "-u", str(HERE / script), *args]
    print(f"\n{'='*70}\n>>> {script} {' '.join(args)}\n{'='*70}")
    rc = subprocess.run(cmd).returncode
    if rc != 0 and not optional:
        print(f"[warn] {script} exited {rc} (continuing)")


def has_key(env: dict, *keys: str) -> bool:
    for k in keys:
        v = env.get(k, "")
        if not v or v.upper().startswith(("REPLACE", "YOUR")):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-heavy", action="store_true", help="skip OSM pbf + DLR loop")
    ap.add_argument("--tiers", type=int, nargs="*", default=None)
    args = ap.parse_args()
    tier_args = ["--tiers", *map(str, args.tiers)] if args.tiers else []

    # ---- A) reference ----
    run("build_india_cities.py")
    run("build_calendar_features.py")

    # ---- B) zero-credential ----
    run("fetch_openmeteo_bulk.py", *tier_args)
    run("fetch_firms_live.py")
    run("fetch_gfs_forecast.py")
    run("fetch_worldcover.py", *tier_args)
    run("fetch_boundaries.py")
    run("fetch_edgar.py")
    if not args.skip_heavy:
        run("fetch_geofabrik_osm.py")
        run("fetch_dlr_tropomi.py", "--products", "HCHO",
            "--start", "2023-11-01", "--end", "2023-11-30")

    # ---- C) credential-gated (only if key present) ----
    env = load_env()
    gated = [
        ("fetch_openaq.py", ("OPENAQ_API_KEY",), tier_args),
        ("fetch_firms_archive.py", ("FIRMS_MAP_KEY",), []),
        ("fetch_gee_satellite.py", ("EE_PROJECT",), tier_args or ["--tiers", "1"]),
        ("fetch_era5.py", ("CDS_API_KEY",), []),
        ("fetch_datagovin_live.py", ("DATA_GOV_IN_API_KEY",), []),
        ("fetch_merra2.py", ("EARTHDATA_USERNAME", "EARTHDATA_PASSWORD"), []),
    ]
    print(f"\n{'#'*70}\n# credential-gated stage (reading {ENV_PATH})\n{'#'*70}")
    for script, keys, sargs in gated:
        if has_key(env, *keys):
            run(script, *sargs, optional=True)
        else:
            print(f"[skip] {script} — set {'/'.join(keys)} in .env to enable")

    print("\nAll done. See datasets/ and 06_DATA_INVENTORY.md for what landed.")


if __name__ == "__main__":
    main()
