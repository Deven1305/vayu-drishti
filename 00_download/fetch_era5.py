"""
CREDENTIAL-GATED (.cdsapirc). ERA5 single-level reanalysis meteorology from the
Copernicus CDS — the "real" reanalysis met (the Open-Meteo pull is an
ERA5-based stand-in already on disk; this adds the authoritative source +
national gridded fields for the 1km mapping).

Submits ONE request per month per year over the India bbox. Requests queue
server-side for minutes-to-hours; the script submits them all and each lands
as a NetCDF when ready (re-run to resume — cdsapi caches).

Setup (see doc 05 s5.5):
  1. https://cds.climate.copernicus.eu -> account -> accept ERA5 licence
  2. create  C:/Users/<you>/.cdsapirc  with url + Personal Access Token
  3. pip install cdsapi
Usage:  python fetch_era5.py --start 2020 --end 2026
"""

from __future__ import annotations

import argparse

from dl_common import DATASETS, INDIA_BBOX_NWSE

OUT_DIR = DATASETS / "03_meteorology" / "era5"
VARIABLES = [
    "boundary_layer_height",
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "2m_temperature", "2m_dewpoint_temperature",
    "surface_pressure", "total_precipitation",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2020)
    ap.add_argument("--end", type=int, default=2026)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import cdsapi  # imported here so file is readable without cdsapi installed
    except ImportError:
        raise SystemExit("[SETUP] pip install cdsapi  (and create C:/Users/<you>/.cdsapirc — see doc 05 s5.5)")
    try:
        client = cdsapi.Client()
    except Exception as ex:  # noqa: BLE001
        raise SystemExit(f"[SETUP] cdsapi could not authenticate — check .cdsapirc. ({ex})")
    n, w, s, e = INDIA_BBOX_NWSE

    for year in range(args.start, args.end + 1):
        for month in range(1, 13):
            out = OUT_DIR / f"era5_india_{year}_{month:02d}.nc"
            if out.exists():
                print(f"  {out.name} exists, skip")
                continue
            print(f"  requesting {year}-{month:02d} ...")
            try:
                client.retrieve(
                    "reanalysis-era5-single-levels",
                    {
                        "product_type": "reanalysis",
                        "variable": VARIABLES,
                        "year": str(year),
                        "month": f"{month:02d}",
                        "day": [f"{d:02d}" for d in range(1, 32)],
                        "time": [f"{h:02d}:00" for h in range(24)],
                        "area": [n, w, s, e],
                        "format": "netcdf",
                    },
                    str(out),
                )
                print(f"    -> {out.name}")
            except Exception as ex:  # noqa: BLE001
                print(f"    {year}-{month:02d} FAILED/queued: {ex}")

    print("\nDone/queued. ERA5 NetCDFs under 03_meteorology/era5/")


if __name__ == "__main__":
    main()
