"""
CREDENTIAL-GATED (Google Earth Engine auth + EE_PROJECT). The gridded satellite
FEATURE time series for the model: TROPOMI NO2/CO/HCHO/SO2/O3/AER_AI (daily),
MODIS MAIAC 1 km AOD, VIIRS nightlights, SRTM DEM, MODIS land cover / NDVI.

Exports per-city daily mean tables (reduceRegions over a small grid around each
city) as CSV to Google Drive -> download from Drive into datasets/02_satellite/
gee_exports/. This is the "server-side crop + reduce" route that makes a
multi-year time series feasible (unlike raw global NetCDF downloads).

Setup:
  1. https://code.earthengine.google.com -> register a NONCOMMERCIAL project
  2. pip install earthengine-api geemap
  3. earthengine authenticate
  4. put the project id in .env as EE_PROJECT=...
Usage:  python fetch_gee_satellite.py --tiers 1     # start with metros
"""

from __future__ import annotations

import argparse

from dl_common import INDIA_BBOX, load_cities, load_env, require

COLLECTIONS = {
    "no2": ("COPERNICUS/S5P/OFFL/L3_NO2", "tropospheric_NO2_column_number_density", 0.75),
    "co": ("COPERNICUS/S5P/OFFL/L3_CO", "CO_column_number_density", 0.5),
    "hcho": ("COPERNICUS/S5P/OFFL/L3_HCHO", "tropospheric_HCHO_column_number_density", 0.5),
    "so2": ("COPERNICUS/S5P/OFFL/L3_SO2", "SO2_column_number_density", 0.5),
    "o3": ("COPERNICUS/S5P/OFFL/L3_O3", "O3_column_number_density", 0.5),
    "aer_ai": ("COPERNICUS/S5P/OFFL/L3_AER_AI", "absorbing_aerosol_index", None),
    "maiac_aod": ("MODIS/061/MCD19A2_GRANULES", "Optical_Depth_055", None),
}
import pandas as pd
START, END = "2023-01-01", pd.Timestamp.now("UTC").strftime("%Y-%m-%d")

# static layers exported once per city point.
# kind: "image" = a single Image asset; "collection" = an ImageCollection
# (take the most-recent image). Getting this right avoids the
# "Asset ... is not an Image" export error.
STATIC = {
    "dem": ("USGS/SRTMGL1_003", "elevation", "image"),
    "nightlights": ("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG", "avg_rad", "collection"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    # default = ALL India cities (138). Pass --tiers 1 to test on the 8 metros first.
    ap.add_argument("--tiers", type=int, nargs="*", default=None)
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    # --only lets you re-submit just some products (e.g. after a partial failure)
    # without re-running the ones whose tasks already started (saves EECU).
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of product names to export, e.g. --only nightlights")
    args = ap.parse_args()

    env = load_env()
    project = require(env, "EE_PROJECT")

    try:
        import ee  # imported here so the file is readable without EE installed
    except ImportError:
        raise SystemExit("[SETUP] pip install earthengine-api geemap  then run: earthengine authenticate")
    try:
        ee.Initialize(project=project)
    except Exception as ex:  # noqa: BLE001
        raise SystemExit(f"[SETUP] EE auth failed — run 'earthengine authenticate' and set EE_PROJECT. ({ex})")
    print(f"EE initialised (project={project})")

    cities = load_cities(tuple(args.tiers) if args.tiers else None)
    print(f"Exporting for {len(cities)} cities "
          f"({'ALL India' if not args.tiers else 'tiers ' + str(args.tiers)})")
    # build a FeatureCollection of city points (buffer 10km -> mean around city)
    feats = [
        ee.Feature(ee.Geometry.Point([r["lon"], r["lat"]]).buffer(10000),
                   {"city_slug": r["city_slug"]})
        for _, r in cities.iterrows()
    ]
    fc = ee.FeatureCollection(feats)

    only = set(args.only) if args.only else None

    for name, (cid, band, qa) in COLLECTIONS.items():
        if only and name not in only:
            continue
        print(f"[{name}] building daily reduceRegions export ...")
        col = ee.ImageCollection(cid).select(band).filterDate(args.start, args.end)

        prod = name  # capture for the closure

        def daily_reduce(img):
            date = img.date().format("YYYY-MM-dd")
            stats = img.reduceRegions(
                collection=fc, reducer=ee.Reducer.mean(), scale=1000)
            # Build each output feature EXPLICITLY with a 'value' property that
            # always exists (null-safe via f.get('mean')). Without this, when the
            # first day's means are null, EE's CSV schema-inference drops the
            # value column for the whole export -> the bug we hit.
            return stats.map(lambda f: ee.Feature(None, {
                "city_slug": f.get("city_slug"),
                "date": date,
                "product": prod,
                "value": f.get("mean"),
            }))

        table = col.map(daily_reduce).flatten()
        task = ee.batch.Export.table.toDrive(
            collection=table,
            description=f"aqi_{name}_{args.start}_{args.end}",
            folder="aqi_gee_exports",
            fileFormat="CSV",
            selectors=["city_slug", "date", "product", "value"],  # FORCE columns
        )
        task.start()
        print(f"  export task started: aqi_{name}_...  (watch https://code.earthengine.google.com/tasks)")

    # static layers (DEM, nightlights) — one value per city, cheap
    for name, (cid, band, kind) in STATIC.items():
        if only and name not in only:
            continue
        print(f"[{name}] static reduceRegions export ...")
        if kind == "image":
            src = ee.Image(cid).select(band)
        else:  # ImageCollection -> most-recent image
            src = ee.ImageCollection(cid).select(band).sort("system:time_start", False).first()
        stats = src.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=500)
        stats = stats.map(lambda f: ee.Feature(None, {
            "city_slug": f.get("city_slug"), "value": f.get("mean")}))
        task = ee.batch.Export.table.toDrive(
            collection=stats, description=f"aqi_static_{name}",
            folder="aqi_gee_exports", fileFormat="CSV",
            selectors=["city_slug", "value"])
        task.start()
        print(f"  export task started: aqi_static_{name}")

    print("\nAll export tasks submitted. Watch them at "
          "https://code.earthengine.google.com/tasks .\n"
          "When they finish, they land in your Google Drive folder 'aqi_gee_exports' — "
          "download the CSVs into datasets/02_satellite/gee_exports/<product>/.\n"
          "EECU note: these are small city-buffer reductions, not full rasters. If the "
          "community 150 EECU-hr/month cap is hit mid-run, just re-run later (finished "
          "tasks stay done) or upgrade the SAME project to Contributor (1000 hr, free) "
          "in the Cloud Console — do NOT make a second account.")


if __name__ == "__main__":
    main()
