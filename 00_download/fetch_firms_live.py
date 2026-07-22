"""
ZERO-CREDENTIAL. FIRMS live active-fire download (last 7 days), all 3 sensors,
cropped to India and saved as clean CSVs.

Sensors:
  VIIRS S-NPP (375 m)  -> primary (sees small stubble fires)
  VIIRS NOAA-20 (375 m)-> second VIIRS bird, more coverage
  MODIS C6.1 (1 km)    -> legacy continuity

The 7-day window is the live demo layer. For the multi-year TRAINING archive
you need a free MAP_KEY -> see fetch_firms_archive.py (credential-gated).

Usage:  python fetch_firms_live.py
"""

from __future__ import annotations

import pandas as pd
import requests

from dl_common import DATASETS, INDIA_BBOX

OUT_DIR = DATASETS / "02_satellite" / "firms_fires" / "live_7day"

SENSORS = {
    "viirs_snpp": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/suomi-npp-viirs-c2/csv/SUOMI_VIIRS_C2_Global_7d.csv",
    "viirs_noaa20": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/noaa-20-viirs-c2/csv/J1_VIIRS_C2_Global_7d.csv",
    "modis": "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_7d.csv",
}


def crop_india(df: pd.DataFrame) -> pd.DataFrame:
    b = INDIA_BBOX
    return df[
        (df["latitude"].between(b["south"], b["north"]))
        & (df["longitude"].between(b["west"], b["east"]))
    ].reset_index(drop=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SENSORS.items():
        print(f"[{name}] downloading global 7-day CSV ...")
        # stream to a temp global file, then crop (global file is 30-40 MB)
        raw = pd.read_csv(url)
        india = crop_india(raw)
        out = OUT_DIR / f"firms_{name}_india_7d.csv"
        india.to_csv(out, index=False)
        print(f"  global {len(raw):,} rows -> India {len(india):,} rows -> {out.name}")
    print("\nDone. India-cropped live fires under 02_satellite/firms_fires/live_7day/")


if __name__ == "__main__":
    main()
