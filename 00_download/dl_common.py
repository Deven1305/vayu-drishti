"""
Shared helpers for every downloader in 00_download/.

- Resolves the canonical datasets/ root (sibling of aqi_hcho_india/).
- Loads the all-India city list.
- Loads credentials from a .env file (no external dependency — tiny parser),
  falling back to real environment variables.
- Defines the India bounding box used for cropping/subsetting everywhere.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

# ---- canonical paths ---------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]          # aqi_hcho_india/
PROJECT_ROOT = REPO_ROOT.parent                          # ISRO/
DATASETS = PROJECT_ROOT / "datasets"
CITIES_CSV = DATASETS / "00_reference" / "india_cities.csv"
ENV_PATH = REPO_ROOT / ".env"

# ---- India bounding box (W, S, E, N) -----------------------------------------
INDIA_BBOX = {"west": 68.0, "south": 6.0, "east": 97.0, "north": 37.0}
# convenience orderings different APIs want:
INDIA_BBOX_WSEN = (68.0, 6.0, 97.0, 37.0)          # FIRMS area API
INDIA_BBOX_NWSE = (37.0, 68.0, 6.0, 97.0)          # ERA5 / CDS "area"

# default temporal ranges (see 02_DATASETS_30DAY_DOWNLOAD_PLAN.md)
MET_START = "2020-01-01"        # Open-Meteo ERA5-based met has real values back to 1940
AQ_START = "2022-08-01"         # Open-Meteo CAMS air-quality begins ~2022-08/09


def today_str() -> str:
    return pd.Timestamp.now("UTC").strftime("%Y-%m-%d")


def load_cities(tiers: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Return the city list, optionally filtered to given tiers (1/2/3)."""
    df = pd.read_csv(CITIES_CSV)
    if tiers is not None:
        df = df[df["tier"].isin(tiers)].reset_index(drop=True)
    return df


def load_env() -> dict[str, str]:
    """
    Parse aqi_hcho_india/.env (KEY=VALUE lines) into a dict, then overlay any
    real environment variables (real env wins). Missing file is fine.
    """
    env: dict[str, str] = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            env[key.strip()] = val.strip().strip('"').strip("'")
    for key in list(env) + [
        "OPENAQ_API_KEY",
        "FIRMS_MAP_KEY",
        "DATA_GOV_IN_API_KEY",
        "EE_PROJECT",
        "EARTHDATA_USERNAME",
        "EARTHDATA_PASSWORD",
        "CDS_API_KEY",
    ]:
        if os.environ.get(key):
            env[key] = os.environ[key]
    return env


def require(env: dict[str, str], key: str) -> str:
    val = env.get(key, "")
    placeholder = not val or val.upper().startswith("REPLACE") or val.upper().startswith("YOUR")
    if placeholder:
        raise SystemExit(
            f"[MISSING CREDENTIAL] {key} is not set.\n"
            f"  Put it in {ENV_PATH} (copy from .env.example) or run:  setx {key} \"...\"\n"
            f"  See 05_DOWNLOADABLE_VS_API_DATASETS.md section 5 for how to obtain it."
        )
    return val
