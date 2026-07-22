"""
Parse the CPCB CCR "Advance Search" station Excel exports (raw 15-min pollutant
concentrations) into clean long-format parquet, and CROSS-CHECK each station's
PM2.5 against the nearest OpenAQ station (the credibility check the deck needs).

Input : datasets/01_ground_truth/cpcb_ccr/<city>/*.xlsx   (as you download them)
Output: datasets/01_ground_truth/cpcb_ccr/<city>/<station>_<year>_clean.parquet
        datasets/01_ground_truth/cpcb_ccr/_crosscheck_vs_openaq.csv

CPCB xlsx layout (auto-detected):
  row 5  -> Station name        row 8/9 -> From/To dates
  row 10 -> header (From Date, To Date, PM2.5, PM10, NO, NO2, NH3, SO2, CO, ...)
  row 11+-> 15-min data
Units: PM2.5/PM10/NO/NO2/NH3/SO2/O3 in ug/m3, CO in mg/m3 (CPCB convention).

Usage:  python cpcb_ccr_ingest.py            # parse all + cross-check
        python cpcb_ccr_ingest.py --no-check # just parse
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dl_common import DATASETS

CCR_DIR = DATASETS / "01_ground_truth" / "cpcb_ccr"
OPENAQ_DIR = DATASETS / "01_ground_truth" / "openaq"
POLLUTANTS = ["PM2.5", "PM10", "NO", "NO2", "NOx", "NH3", "SO2", "CO", "Ozone", "O3"]


def parse_one(path: str) -> pd.DataFrame | None:
    raw = pd.read_excel(path, header=None)
    # station name (row where col0 == 'Station')
    station = None
    header_row = None
    for i in range(min(25, len(raw))):
        c0 = str(raw.iloc[i, 0]).strip()
        if c0 == "Station":
            station = str(raw.iloc[i, 2]).strip()
        if c0 in ("From Date", "FromDate"):
            header_row = i
            break
    if header_row is None:
        print(f"  ! could not find header row in {Path(path).name}")
        return None
    df = pd.read_excel(path, header=header_row)
    df = df.dropna(how="all")
    # normalise column names
    df.columns = [str(c).strip() for c in df.columns]
    ts_col = [c for c in df.columns if c.lower().startswith("from")][0]
    df["datetime"] = pd.to_datetime(df[ts_col], errors="coerce", dayfirst=True)
    df = df.dropna(subset=["datetime"])
    # keep pollutant columns present
    keep = {}
    for c in df.columns:
        cl = c.replace(" ", "").replace("(ug/m3)", "").replace("(mg/m3)", "")
        for p in POLLUTANTS:
            if cl.lower() == p.replace(".", "").lower() or cl.lower() == p.lower():
                keep[c] = p
    long = df[["datetime", *keep.keys()]].rename(columns=keep)
    for p in keep.values():
        long[p] = pd.to_numeric(long[p], errors="coerce")
    long["station"] = station
    return long


def parse_all() -> pd.DataFrame:
    frames = []
    for path in glob.glob(str(CCR_DIR / "*" / "*.xlsx")):
        city = Path(path).parent.name
        df = parse_one(path)
        if df is None or df.empty:
            continue
        df["city"] = city
        year = df["datetime"].dt.year.mode().iloc[0]
        slug = re.sub(r"[^a-z0-9]+", "_", str(df["station"].iloc[0]).lower()).strip("_")
        out = CCR_DIR / city / f"{slug}_{year}_clean.parquet"
        df.to_parquet(out, index=False)
        print(f"  {city}/{Path(path).name}: {df['station'].iloc[0]} {year} "
              f"-> {len(df):,} rows, {df.filter(POLLUTANTS).notna().any().sum()} pollutants")
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _openaq_daily_pm25(city: str) -> pd.Series | None:
    """City-wide OpenAQ daily PM2.5 (date -> value), tz-naive, or None."""
    path = OPENAQ_DIR / f"{city}_openaq_days.parquet"
    if not path.exists():
        return None
    o = pd.read_parquet(path, columns=["parameter", "datetime_utc", "value"])
    o = o[o["parameter"] == "pm25"]
    if o.empty:
        return None
    # strip tz by string-slicing the date (robust, no tz ops that can segfault)
    d = o["datetime_utc"].astype(str).str.slice(0, 10)
    return o.assign(date=d).groupby("date")["value"].mean()


def crosscheck(cpcb: pd.DataFrame) -> None:
    """Compare each CPCB station's daily PM2.5 vs the same city's OpenAQ PM2.5."""
    if cpcb.empty or "PM2.5" not in cpcb.columns:
        print("  (no CPCB PM2.5 to cross-check)", flush=True)
        return
    cpcb = cpcb.copy()
    cpcb["date"] = cpcb["datetime"].astype(str).str.slice(0, 10)
    rows = []
    oaq_cache: dict[str, pd.Series | None] = {}
    for (city, station), g in cpcb.groupby(["city", "station"]):
        if city not in oaq_cache:
            oaq_cache[city] = _openaq_daily_pm25(city)
        oa = oaq_cache[city]
        if oa is None:
            continue
        cp = g.groupby("date")["PM2.5"].mean()
        common = cp.index.intersection(oa.index)
        if len(common) < 10:
            continue
        # to clean float numpy arrays (pandas .corr() can segfault on 3.0/numpy2)
        a = pd.to_numeric(cp.loc[common], errors="coerce").to_numpy(dtype="float64")
        b = pd.to_numeric(oa.loc[common], errors="coerce").to_numpy(dtype="float64")
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        if len(a) < 10 or a.std() == 0 or b.std() == 0:
            continue
        # Pearson r via element-wise ops (avoids np.corrcoef's BLAS path, which
        # can hard-crash when numpy's LAPACK DLLs aren't on PATH)
        am, bm = a.mean(), b.mean()
        r = float(((a - am) * (b - bm)).sum()
                  / np.sqrt(((a - am) ** 2).sum() * ((b - bm) ** 2).sum()))
        rows.append({"city": city, "cpcb_station": station, "overlap_days": int(len(a)),
                     "corr_r": round(r, 3),
                     "mean_bias_ugm3": round(float((a - b).mean()), 1),
                     "cpcb_mean": round(float(a.mean()), 1),
                     "openaq_mean": round(float(b.mean()), 1)})
    if rows:
        out = CCR_DIR / "_crosscheck_vs_openaq.csv"
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\n  cross-check -> {out.name}:", flush=True)
        print(pd.DataFrame(rows).to_string(index=False), flush=True)
        print("\n  (high corr_r + small bias = CPCB and OpenAQ agree = credibility slide)", flush=True)
    else:
        print("  (no overlapping CPCB/OpenAQ station-days found yet)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-check", action="store_true")
    args = ap.parse_args()
    print("Parsing CPCB CCR station exports ...")
    cpcb = parse_all()
    if cpcb.empty:
        print("No CPCB xlsx files found under datasets/01_ground_truth/cpcb_ccr/<city>/")
        return
    print(f"\nParsed {cpcb['station'].nunique()} stations across {cpcb['city'].nunique()} cities.")
    if not args.no_check:
        crosscheck(cpcb)


if __name__ == "__main__":
    main()
