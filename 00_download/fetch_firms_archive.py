"""
CREDENTIAL-GATED (FIRMS_MAP_KEY). Multi-year FIRMS active-fire ARCHIVE for the
whole India bbox — the training-grade fire history (the live 7-day pull in
fetch_firms_live.py is only for the demo layer).

Uses the FIRMS area API (max 10 days per call -> the script loops in 10-day
chunks). VIIRS S-NPP standard-processing archive is primary; add NOAA-20 and
MODIS by editing SENSORS.

Setup:  put FIRMS_MAP_KEY in .env  (instant: https://firms.modaps.eosdis.nasa.gov/api/map_key/)
Usage:  python fetch_firms_archive.py                     # 2020-09-01 -> today
        python fetch_firms_archive.py --start 2022-09-01
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import time

import pandas as pd
import requests

from dl_common import DATASETS, INDIA_BBOX_WSEN, load_env, require

OUT_DIR = DATASETS / "02_satellite" / "firms_fires" / "archive"
# SP = standard-processing archive (multi-year). The area API caps SP at 5 days
# per call, so we loop in 5-day chunks. VIIRS S-NPP is primary (375 m, sees
# small stubble fires); MODIS gives longer-baseline continuity.
SENSORS = ["VIIRS_SNPP_SP", "MODIS_SP"]
BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"


def chunks(start: dt.date, end: dt.date, days: int = 5):
    d = start
    while d <= end:
        yield d, min(d + dt.timedelta(days=days - 1), end)
        d += dt.timedelta(days=days)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-09-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    args = ap.parse_args()

    env = load_env()
    key = require(env, "FIRMS_MAP_KEY")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    w, s, e, n = INDIA_BBOX_WSEN
    area = f"{w},{s},{e},{n}"
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end)

    for sensor in SENSORS:
        frames = []
        print(f"[{sensor}] {start} -> {end} in 5-day chunks ...", flush=True)
        for c0, c1 in chunks(start, end):
            span = (c1 - c0).days + 1
            url = f"{BASE}/{key}/{sensor}/{area}/{span}/{c0.isoformat()}"
            try:
                r = requests.get(url, timeout=90)
                if r.status_code == 200 and r.text.strip() and not r.text.startswith("<"):
                    df = pd.read_csv(io.StringIO(r.text))
                    if len(df):
                        frames.append(df)
                elif "Invalid" in r.text or "error" in r.text.lower():
                    print(f"  {c0}: {r.text[:80]}")
            except requests.RequestException as ex:
                print(f"  {c0}: {ex}")
            time.sleep(0.5)
        if frames:
            out = OUT_DIR / f"firms_{sensor.lower()}_india_{args.start}_to_{args.end}.csv"
            pd.concat(frames, ignore_index=True).to_csv(out, index=False)
            n_rows = sum(len(f) for f in frames)
            print(f"  -> {out.name}  ({n_rows:,} detections)")

    print("\nDone. Fire archive under 02_satellite/firms_fires/archive/")


if __name__ == "__main__":
    main()
