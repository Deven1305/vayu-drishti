"""
Download the Kaggle India Air Quality dataset (CPCB station data 2015-2020).

Dataset: rohanrao/air-quality-data-in-india
Files used:
  - city_day.csv   -> daily city-level AQI (pre-computed, good for quick prototyping)
  - station_day.csv -> daily station-level pollutant concentrations (primary use)
  - station_hour.csv -> hourly, used to compute ≥16h daily means for CPCB compliance

Run:
    pip install kaggle
    kaggle datasets download -d rohanrao/air-quality-data-in-india -p data/raw/kaggle_aqi --unzip
Or set KAGGLE_USERNAME / KAGGLE_KEY env vars and run this script directly.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "kaggle_aqi"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# -- fallback: direct Kaggle API call -----------------------------------------

def download_via_kaggle_api() -> None:
    """Use kaggle CLI (preferred) or kagglehub."""
    try:
        import kaggle  # noqa: F401 – triggers credential check
        os.system(
            f"kaggle datasets download -d rohanrao/air-quality-data-in-india "
            f"-p {RAW_DIR} --unzip"
        )
        print(f"[OK] Kaggle download complete -> {RAW_DIR}")
    except ImportError:
        print("[WARN] kaggle package not found. Install with: pip install kaggle")
        print("       Then set ~/.kaggle/kaggle.json with your API credentials.")
        _stub_synthetic()


def _stub_synthetic() -> None:
    """Generate tiny synthetic CSVs so downstream code runs immediately."""
    import numpy as np

    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    cities = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru",
              "Hyderabad", "Ahmedabad", "Pune", "Jaipur", "Lucknow"]
    rows = []
    for city in cities:
        for d in dates:
            pm25 = float(rng.lognormal(4.0, 0.6))
            pm10 = pm25 * rng.uniform(1.5, 2.5)
            no2  = float(rng.lognormal(3.5, 0.5))
            so2  = float(rng.lognormal(2.5, 0.7))
            co   = float(rng.lognormal(0.3, 0.5))
            o3   = float(rng.lognormal(3.2, 0.4))
            rows.append({
                "City": city,
                "Date": d.strftime("%Y-%m-%d"),
                "PM2.5": round(pm25, 2),
                "PM10":  round(pm10, 2),
                "NO2":   round(no2, 2),
                "SO2":   round(so2, 2),
                "CO":    round(co, 3),
                "O3":    round(o3, 2),
                "NOx":   round(no2 * rng.uniform(1.0, 1.4), 2),
                "NH3":   round(float(rng.lognormal(2.0, 0.6)), 2),
                "Benzene":  round(float(rng.lognormal(0.5, 0.7)), 3),
                "Toluene":  round(float(rng.lognormal(1.2, 0.6)), 3),
                "Xylene":   round(float(rng.lognormal(0.8, 0.6)), 3),
                "AQI": None,           # computed in preprocess
                "AQI_Bucket": None,
            })
    df = pd.DataFrame(rows)
    out = RAW_DIR / "city_day.csv"
    df.to_csv(out, index=False)
    print(f"[STUB] Synthetic city_day.csv written -> {out}  # TODO: replace with real Kaggle data")


# -- load helpers used by preprocess ------------------------------------------

def load_city_day(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return city_day.csv with Date parsed and obvious outliers clipped."""
    path = raw_dir / "city_day.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run download_via_kaggle_api() first."
        )
    df = pd.read_csv(path, parse_dates=["Date"])
    # CPCB limits: PM2.5 ≤ 999, CO in mg/m³ -> keep as-is (Kaggle uses mg/m³)
    df["PM2.5"] = df["PM2.5"].clip(0, 999)
    df["PM10"]  = df["PM10"].clip(0, 999)
    df["NO2"]   = df["NO2"].clip(0, 400)
    df["SO2"]   = df["SO2"].clip(0, 800)
    df["O3"]    = df["O3"].clip(0, 400)
    df["CO"]    = df["CO"].clip(0, 50)
    df.dropna(subset=["PM2.5"], inplace=True)
    return df


def load_station_day(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Return station_day.csv (has StationId, City, State columns)."""
    path = raw_dir / "station_day.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return pd.read_csv(path, parse_dates=["Date"])


if __name__ == "__main__":
    download_via_kaggle_api()

