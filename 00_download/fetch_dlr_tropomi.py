"""
ZERO-CREDENTIAL. Sentinel-5P TROPOMI L3 daily NetCDFs from the DLR open
archive (no login). Resumable: skips days already on disk, safe to stop/
restart. Downloads per product per day, scraping each day's folder index for
the exact .nc filename.

IMPORTANT scale note: these are GLOBAL daily L3 files (~30-40 MB each).
Full range x 5 products = ~6,500 files / hundreds of GB -> NOT sane to pull
whole. So this script defaults to the burning-season windows only
(Oct 1 - Dec 15), which is what the HCHO-hotspot / fire-transport science
(ISRO Objective 2) actually needs. For the multi-year gridded TIME SERIES
used as model features, use Google Earth Engine instead (server-side crop +
reduceRegions) -> fetch_gee_satellite.py.

Products: HCHO, SO2, O3, AI (aerosol index), AOD.  (NO2/CO are not in DLR L3.)

Usage:
  python fetch_dlr_tropomi.py                         # HCHO, burning seasons 2023+2024
  python fetch_dlr_tropomi.py --products HCHO SO2     # more products
  python fetch_dlr_tropomi.py --start 2024-10-01 --end 2024-11-30
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import time

import requests

from dl_common import DATASETS

BASE = "https://download.geoservice.dlr.de/S5P_TROPOMI/files/L3"
OUT_ROOT = DATASETS / "02_satellite" / "dlr_tropomi"

# product -> the folder-name token used in the DLR tree
PRODUCT_TOKEN = {
    "HCHO": "OFFL_01_L3_HCHO",
    "SO2": "OFFL_01_L3_SO2",
    "O3": "OFFL_01_L3_O3",
    "AI": "OFFL_01_L3_AI",
    "AOD": "OFFL_01_L3_AOD",
}


def daterange(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        yield d
        d += dt.timedelta(days=1)


def burning_season_days(years=(2023, 2024)):
    days = []
    for y in years:
        days += list(daterange(dt.date(y, 10, 1), dt.date(y, 12, 15)))
    return days


def fetch_day_product(day: dt.date, product: str) -> bool:
    token = PRODUCT_TOKEN[product]
    ymd = day.strftime("%Y%m%d")
    day_url = f"{BASE}/{day:%Y/%m/%d}/"
    out_dir = OUT_ROOT / product.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    # already have it?
    existing = list(out_dir.glob(f"*{token.split('_')[-1]}_{ymd}*.nc"))
    if existing:
        return True
    try:
        idx = requests.get(day_url, timeout=60)
        if idx.status_code != 200:
            return False
        # find the product folder for this day, then its .nc file
        folder_match = re.search(rf'href="(S5P_DLR_{token}_{ymd}[^"/]*)/"', idx.text)
        if not folder_match:
            return False
        folder = folder_match.group(1)
        sub = requests.get(f"{day_url}{folder}/", timeout=60)
        nc_match = re.search(r'href="([^"]+\.nc)"', sub.text)
        if not nc_match:
            return False
        nc = nc_match.group(1)
        # retry: DLR occasionally drops the connection mid-file (IncompleteRead)
        for attempt in range(4):
            try:
                r = requests.get(f"{day_url}{folder}/{nc}", timeout=300, stream=True)
                if r.status_code != 200:
                    break
                content = r.content  # forces full read; raises on IncompleteRead
                if len(content) > 10000:
                    (out_dir / nc).write_bytes(content)
                    print(f"  {product} {ymd} -> {len(content)/1e6:.1f} MB")
                    return True
            except Exception as e:  # noqa: BLE001  (IncompleteRead, timeout, etc.)
                if attempt == 3:
                    print(f"  {product} {ymd} -> FAILED after 4 tries: {str(e)[:70]}")
                else:
                    time.sleep(5 * (attempt + 1))
    except requests.RequestException as e:
        print(f"  {product} {ymd} -> FAILED {e}")
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--products", nargs="*", default=["HCHO"], choices=list(PRODUCT_TOKEN))
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    args = ap.parse_args()

    if args.start and args.end:
        days = list(daterange(
            dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)))
    else:
        days = burning_season_days()

    print(f"{len(args.products)} products x {len(days)} days "
          f"({days[0]}..{days[-1]}); resumable.\n")
    got = 0
    for product in args.products:
        for day in days:
            if fetch_day_product(day, product):
                got += 1
    print(f"\nDone. {got} files present under 02_satellite/dlr_tropomi/")
    print("For the multi-year gridded feature time series, use fetch_gee_satellite.py.")


if __name__ == "__main__":
    main()
