"""
Analyze how many of the 138 India cities each dataset actually covers, flag
gaps (state-wise and city-wise), and confirm every source. Writes a full
report to datasets/00_reference/DATA_COVERAGE_REPORT.md and prints a summary.

Run:  python 03_evaluate/analyze_coverage.py
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "datasets"
CITIES = pd.read_csv(ROOT / "00_reference" / "india_cities.csv")
ALL_SLUGS = set(CITIES["city_slug"])


def slugs_in(folder: str, pattern: str, split_on: str) -> set[str]:
    out = set()
    for f in glob.glob(str(ROOT / folder / pattern)):
        name = os.path.basename(f)
        slug = name.split(split_on)[0]
        if slug in ALL_SLUGS:
            out.add(slug)
    return out


def coverage_row(label: str, have: set[str]) -> dict:
    missing = ALL_SLUGS - have
    return {"dataset": label, "cities": len(have), "of": len(ALL_SLUGS),
            "pct": round(100 * len(have) / len(ALL_SLUGS), 1),
            "missing": sorted(missing)}


def main() -> None:
    rows = []
    # per-city datasets
    rows.append(coverage_row("Open-Meteo meteorology (2020+)",
                             slugs_in("03_meteorology/open_meteo/archive_met", "*_met.csv", "_met")))
    rows.append(coverage_row("Open-Meteo air quality/CAMS (2022+)",
                             slugs_in("03_meteorology/open_meteo/archive_air_quality", "*_aq.csv", "_aq")))
    rows.append(coverage_row("Open-Meteo 72h forecast",
                             slugs_in("03_meteorology/open_meteo/forecast", "*_forecast_latest.csv", "_forecast")))
    rows.append(coverage_row("OpenAQ ground truth (CPCB)",
                             slugs_in("01_ground_truth/openaq", "*_openaq_days.parquet", "_openaq")))

    cov = pd.DataFrame([{k: r[k] for k in ("dataset", "cities", "of", "pct")} for r in rows])
    print("=== PER-CITY DATASET COVERAGE ===")
    print(cov.to_string(index=False))

    # statewise coverage for OpenAQ (the ground truth — most important to check)
    oaq = slugs_in("01_ground_truth/openaq", "*_openaq_days.parquet", "_openaq")
    CITIES["oaq"] = CITIES["city_slug"].isin(oaq)
    state_cov = CITIES.groupby("state").agg(
        total=("city_slug", "size"), with_openaq=("oaq", "sum")).reset_index()
    state_cov["gap"] = state_cov["total"] - state_cov["with_openaq"]
    print("\n=== STATE-WISE OpenAQ ground-truth coverage (gaps = states w/o CPCB-on-OpenAQ) ===")
    print(state_cov.sort_values("gap", ascending=False).to_string(index=False))

    # national / grid datasets (not per-city) — presence check
    nat = {
        "FIRMS live (3 sensors)": len(glob.glob(str(ROOT/"02_satellite/firms_fires/live_7day/*.csv"))),
        "FIRMS archive": len(glob.glob(str(ROOT/"02_satellite/firms_fires/archive/*.csv"))),
        "DLR TROPOMI HCHO": len(glob.glob(str(ROOT/"02_satellite/dlr_tropomi/hcho/*.nc"))),
        "GEE exports (Drive->local)": len(glob.glob(str(ROOT/"02_satellite/gee_exports/**/*.csv"), recursive=True)),
        "ERA5 monthly": len(glob.glob(str(ROOT/"03_meteorology/era5/*.nc"))),
        "MERRA-2 granules": len(glob.glob(str(ROOT/"03_meteorology/merra2/*.nc4"))),
        "GFS forecast": len(glob.glob(str(ROOT/"03_meteorology/gfs_forecast/*.grib2"))),
        "WorldCover tiles": len(glob.glob(str(ROOT/"04_landuse_activity/worldcover/*.tif"))),
        "City ward files": len({f.lower() for f in
                                glob.glob(str(ROOT/"04_landuse_activity/wards/*.geojson"))
                                + glob.glob(str(ROOT/"04_landuse_activity/wards/*.GeoJSON"))}),
        "EDGAR sector grids": len(glob.glob(str(ROOT/"05_attribution_groundtruth/edgar/**/*.zip"), recursive=True)),
        "CPCB CCR clean stations": len(glob.glob(str(ROOT/"01_ground_truth/cpcb_ccr/**/*_clean.parquet"), recursive=True)),
    }
    print("\n=== NATIONAL / GRID DATASETS (file counts) ===")
    for k, v in nat.items():
        print(f"  {k}: {v}")

    # write report
    write_report(cov, state_cov, rows, nat)
    print(f"\nFull report -> {ROOT/'00_reference'/'DATA_COVERAGE_REPORT.md'}")


def write_report(cov, state_cov, rows, nat):
    out = ROOT / "00_reference" / "DATA_COVERAGE_REPORT.md"
    L = []
    L.append("# DATA_COVERAGE_REPORT.md")
    L.append("## Auto-generated coverage audit of every downloaded dataset\n")
    L.append(f"Target city universe: **{len(ALL_SLUGS)} cities** across "
             f"**{CITIES['state'].nunique()} states/UTs** (see india_cities.csv).\n")
    L.append("### Per-city dataset coverage\n")
    L.append("| Dataset | Cities | of | % |")
    L.append("|---|---|---|---|")
    for _, r in cov.iterrows():
        L.append(f"| {r['dataset']} | {r['cities']} | {r['of']} | {r['pct']} |")
    L.append("\n### Cities missing from each per-city dataset\n")
    for r in rows:
        if r["missing"]:
            L.append(f"- **{r['dataset']}** missing {len(r['missing'])}: {', '.join(r['missing'])}")
        else:
            L.append(f"- **{r['dataset']}**: complete (all {r['of']}) ✅")
    L.append("\n### State-wise OpenAQ ground-truth coverage\n")
    L.append("| State/UT | cities | with OpenAQ | gap |")
    L.append("|---|---|---|---|")
    for _, r in state_cov.sort_values("gap", ascending=False).iterrows():
        L.append(f"| {r['state']} | {r['total']} | {r['with_openaq']} | {r['gap']} |")
    L.append("\n### National / grid datasets (file counts)\n")
    L.append("| Dataset | files |")
    L.append("|---|---|")
    for k, v in nat.items():
        L.append(f"| {k} | {v} |")
    out.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
