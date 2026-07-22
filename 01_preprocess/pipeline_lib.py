"""
pipeline_lib.py — shared preprocessing + feature library for the AQI forecast
pipeline described in 08_EDA_REPORT.md and 09_MODEL_TRAINING_PLAN.md.

Every function here is the concrete implementation of a doc-09 §3 skeleton,
wired to the ACTUAL schemas on disk (verified 2026-07, see docstrings).

IMPORTANT run note: always execute under the activated `aqi` conda env
    conda run -n aqi python <script>
Calling the env's python.exe directly from Git Bash crashes numpy BLAS ops.

Datasets root layout used here:
  datasets/00_reference/india_cities.csv
  datasets/01_ground_truth/openaq/<slug>_openaq_days.parquet
  datasets/01_ground_truth/cpcb_ccr/<city>/<station>_<year>_clean.parquet
  datasets/03_meteorology/open_meteo/archive_met/<slug>_met.csv
  datasets/03_meteorology/open_meteo/archive_air_quality/<slug>_aq.csv
  datasets/03_meteorology/era5/era5_india_YYYY_MM.nc   (ZIP-wrapped!)
  datasets/02_satellite/firms_fires/archive/firms_viirs_snpp_sp_india_*.csv
  datasets/02_satellite/gee_exports/aqi_static_{dem,nightlights}.csv
  datasets/02_satellite/gee_exports/aqi_<pollutant>_*.csv   (value col, when re-exported)
  datasets/06_calendar/daily_calendar_features_2020_2026.csv
"""

from __future__ import annotations

import glob
import warnings
import zipfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- paths -----
REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parent / "datasets"
PROC = REPO / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
CACHE = PROC / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

OPENAQ_DIR = DATA / "01_ground_truth" / "openaq"
CPCB_DIR = DATA / "01_ground_truth" / "cpcb_ccr"
MET_DIR = DATA / "03_meteorology" / "open_meteo" / "archive_met"
CAMS_DIR = DATA / "03_meteorology" / "open_meteo" / "archive_air_quality"
ERA5_DIR = DATA / "03_meteorology" / "era5"
FIRMS_DIR = DATA / "02_satellite" / "firms_fires" / "archive"
GEE_DIR = DATA / "02_satellite" / "gee_exports"
CAL_CSV = DATA / "06_calendar" / "daily_calendar_features_2020_2026.csv"
CITIES_CSV = DATA / "00_reference" / "india_cities.csv"

IST = "Asia/Kolkata"

# OpenAQ reports NO2/SO2/O3 in ppb, CO in ppb; PM in µg/m³ already (doc08 §2.1)
PPB_TO_UGM3 = {"no2": 1.88, "so2": 2.62, "o3": 1.96}
CO_PPB_TO_MGM3 = 1.145 / 1000.0
POLLUTANTS = ["pm25", "pm10", "no2", "so2", "o3", "co"]


# ------------------------------------------------------------ small utils ---
def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """BLAS-free Pearson r (np.corrcoef can hard-crash in this env)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return float("nan")
    am, bm = a.mean(), b.mean()
    return float(((a - am) * (b - bm)).sum()
                 / np.sqrt(((a - am) ** 2).sum() * ((b - bm) ** 2).sum()))


def load_cities() -> pd.DataFrame:
    return pd.read_csv(CITIES_CSV)


def _utc_to_ist_date(s: pd.Series) -> pd.Series:
    """UTC timestamp -> IST calendar date (India reports days in IST)."""
    t = pd.to_datetime(s, utc=True, errors="coerce")
    return (t + pd.Timedelta(hours=5, minutes=30)).dt.date


# ============================================================================
#  OpenAQ  (doc09 §3.1)  — daily target table, one row per (city, date)
# ============================================================================
def clean_openaq_to_daily(slug: str) -> pd.DataFrame | None:
    """
    Load one city's OpenAQ parquet, convert units, drop non-physical values,
    kill stuck-sensor runs, then collapse to city-daily medians across stations.

    Returns wide df: date + pm25/pm10/no2/so2/o3/co (µg/m³, CO mg/m³), or None.
    """
    f = OPENAQ_DIR / f"{slug}_openaq_days.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f, columns=["location_id", "parameter", "datetime_utc", "value"])
    d = d[d["parameter"].isin(POLLUTANTS)].copy()
    if d.empty:
        return None

    # unit conversion (ppb -> µg/m³; CO ppb -> mg/m³)  — doc08 §2.1
    for p, k in PPB_TO_UGM3.items():
        m = d["parameter"] == p
        d.loc[m, "value"] *= k
    m_co = d["parameter"] == "co"
    d.loc[m_co, "value"] *= CO_PPB_TO_MGM3

    # physical-range gate (CO in mg/m³ has a different ceiling)
    d = d[d["value"] > 0]
    d = d[~(((d["parameter"] != "co") & (d["value"] > 2000))
            | ((d["parameter"] == "co") & (d["value"] > 60)))]

    # stuck-sensor guard: drop runs of the EXACT same value length > 6 (doc09 §3.1)
    d = d.sort_values(["location_id", "parameter", "datetime_utc"])
    grp = d.groupby(["location_id", "parameter"])["value"]
    run_len = grp.transform(lambda s: s.groupby((s != s.shift()).cumsum()).transform("size"))
    d = d[run_len <= 6]

    d["date"] = _utc_to_ist_date(d["datetime_utc"])
    # city-daily = median across stations (robust to one bad station) — doc08 §2.4
    daily = (d.groupby(["date", "parameter"])["value"].median()
               .unstack("parameter").reset_index())
    daily["date"] = pd.to_datetime(daily["date"])
    for p in POLLUTANTS:
        if p not in daily.columns:
            daily[p] = np.nan
    daily["city_slug"] = slug
    return daily[["city_slug", "date"] + POLLUTANTS].sort_values("date")


# ============================================================================
#  ERA5 zip-wrapped reader  (doc09 §3.4 / doc08 §4.2)
# ============================================================================
def open_era5(path: Path):
    """The new CDS API delivers ZIP archives saved under the .nc name."""
    import xarray as xr
    path = Path(path)
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        members = [n for n in z.namelist() if n.endswith(".nc")]
        tmp = Path(tempfile.mkdtemp())
        parts = [xr.open_dataset(z.extract(m, tmp)) for m in members]
        ds = xr.merge(parts, compat="override") if len(parts) > 1 else parts[0]
        return ds, members
    return xr.open_dataset(path), []


def build_blh_fill_cache() -> pd.DataFrame:
    """
    Precompute the ERA5 BLH fill for the 2024-01..2024-06 Open-Meteo gap
    (doc08 finding #9), ALL cities in one pass per month (open each zip once).
    Cached to data/processed/cache/blh_era5_fill.parquet.
    Returns long df: city_slug, time(UTC hourly), blh_era5.
    """
    out = CACHE / "blh_era5_fill.parquet"
    if out.exists():
        return pd.read_parquet(out)
    cities = load_cities()
    frames = []
    for y in (2024,):
        for m in range(1, 7):
            f = ERA5_DIR / f"era5_india_{y}_{m:02d}.nc"
            if not f.exists():
                warnings.warn(f"ERA5 missing {f.name} — BLH gap for {y}-{m:02d} stays NaN")
                continue
            ds, _ = open_era5(f)
            blh = ds["blh"]
            tname = "valid_time" if "valid_time" in blh.dims else \
                    [d for d in blh.dims if "time" in d.lower()][0]
            # vectorised nearest-cell sample for all cities at once
            lat = ("points", cities["lat"].values)
            lon = ("points", cities["lon"].values)
            import xarray as xr
            sampled = blh.sel(latitude=xr.DataArray(cities["lat"].values, dims="points"),
                              longitude=xr.DataArray(cities["lon"].values, dims="points"),
                              method="nearest")
            df = sampled.to_dataframe(name="blh_era5").reset_index()
            df["city_slug"] = df["points"].map(dict(enumerate(cities["city_slug"])))
            df = df.rename(columns={tname: "time"})
            frames.append(df[["city_slug", "time", "blh_era5"]])
            ds.close()
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["city_slug", "time", "blh_era5"])
    res["time"] = pd.to_datetime(res["time"]).dt.tz_localize("UTC")
    res.to_parquet(out, index=False)
    return res


# ============================================================================
#  Open-Meteo met -> daily  (doc09 §3.3)
# ============================================================================
def _circular_mean_deg(deg: pd.Series) -> float:
    r = np.deg2rad(deg.dropna().values)
    if len(r) == 0:
        return np.nan
    return float(np.rad2deg(np.arctan2(np.sin(r).mean(), np.cos(r).mean())) % 360)


def load_met_daily(slug: str, blh_fill: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """
    Hourly Open-Meteo met -> city-daily aggregates, with the 2024-H1 BLH gap
    filled from ERA5 (doc08 #9) and derived features (vent index, tendencies).
    """
    f = MET_DIR / f"{slug}_met.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, parse_dates=["time"])
    d["time"] = pd.to_datetime(d["time"], utc=True)

    # --- BLH gap fill (doc08 #9) ---
    if blh_fill is not None and not blh_fill.empty:
        gap = d["boundary_layer_height"].isna()
        if gap.any():
            fill = blh_fill[blh_fill["city_slug"] == slug].set_index("time")["blh_era5"]
            if len(fill):
                d.loc[gap, "boundary_layer_height"] = (
                    d.loc[gap, "time"].map(fill).astype(float).values)
    d["blh_is_era5_fill"] = 0
    d.loc[d["boundary_layer_height"].notna() &
          (d["time"].dt.year == 2024) & (d["time"].dt.month <= 6), "blh_is_era5_fill"] = 1

    d["ist_date"] = (d["time"] + pd.Timedelta(hours=5, minutes=30)).dt.date
    d["vent"] = d["boundary_layer_height"] * d["wind_speed_10m"]

    g = d.groupby("ist_date")
    daily = pd.DataFrame({
        "blh_mean": g["boundary_layer_height"].mean(),
        "blh_min": g["boundary_layer_height"].min(),
        "vent_mean": g["vent"].mean(),
        "ws_mean": g["wind_speed_10m"].mean(),
        "wdir_mean": g["wind_direction_10m"].apply(_circular_mean_deg),
        "t2m_mean": g["temperature_2m"].mean(),
        "t2m_min": g["temperature_2m"].min(),
        "t2m_max": g["temperature_2m"].max(),
        "rh_mean": g["relative_humidity_2m"].mean(),
        "sp_mean": g["surface_pressure"].mean(),
        "precip_sum": g["precipitation"].sum(),
        "cloud_mean": g["cloud_cover"].mean(),
        "blh_fill_frac": g["blh_is_era5_fill"].mean(),
    }).reset_index().rename(columns={"ist_date": "date"})
    daily["date"] = pd.to_datetime(daily["date"])
    daily["sp_tend_1d"] = daily["sp_mean"].diff()
    daily["wdir_sin"] = np.sin(np.deg2rad(daily["wdir_mean"]))
    daily["wdir_cos"] = np.cos(np.deg2rad(daily["wdir_mean"]))
    daily["city_slug"] = slug
    return daily


# ============================================================================
#  CAMS (Open-Meteo AQ) -> daily  (doc09 §3.5)  — feature + baseline, not target
# ============================================================================
def load_cams_daily(slug: str) -> pd.DataFrame | None:
    f = CAMS_DIR / f"{slug}_aq.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f, parse_dates=["time"])
    d["time"] = pd.to_datetime(d["time"], utc=True)
    d["date"] = pd.to_datetime((d["time"] + pd.Timedelta(hours=5, minutes=30)).dt.date)
    g = d.groupby("date")
    daily = pd.DataFrame({
        "cams_pm25": g["pm2_5"].mean(),
        "cams_pm10": g["pm10"].mean(),
        "cams_no2": g["nitrogen_dioxide"].mean(),
        "cams_so2": g["sulphur_dioxide"].mean(),
        "cams_o3": g["ozone"].mean(),
        "cams_co": g["carbon_monoxide"].mean(),
        "cams_aod": g["aerosol_optical_depth"].mean(),
        "cams_dust": g["dust"].mean(),
    }).reset_index()
    daily["city_slug"] = slug
    return daily


# ============================================================================
#  FIRMS fires -> per-(city,date) upwind features  (doc09 §3.6)
# ============================================================================
def build_fire_features(wind_by_city: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Precompute daily fire exposure per city with a cKDTree per day
    (fast over 5.5M detections). Ring counts within 300/500 km + FRP sums,
    plus an upwind 45° cone count when a same-day mean wind direction is given.

    wind_by_city: optional df [city_slug, date, wdir_mean] to enable the cone.
    Cached to data/processed/cache/fire_features.parquet.
    """
    out = CACHE / "fire_features.parquet"
    if out.exists():
        return pd.read_parquet(out)
    from scipy.spatial import cKDTree

    fcsv = sorted(glob.glob(str(FIRMS_DIR / "firms_viirs_snpp_sp_india_*.csv")))
    if not fcsv:
        warnings.warn("no VIIRS FIRMS archive found")
        return pd.DataFrame(columns=["city_slug", "date"])
    fires = pd.read_csv(fcsv[0], usecols=["latitude", "longitude", "acq_date", "frp"])
    # live NRT detections (written by live_update.fetch_live_fires) extend the
    # archive so fire features stay real for TODAY, not frozen at download date
    live = FIRMS_DIR.parent / "live_nrt.csv"
    if live.exists():
        try:
            lv = pd.read_csv(live, usecols=["latitude", "longitude", "acq_date", "frp"])
            fires = pd.concat([fires, lv], ignore_index=True).drop_duplicates(
                subset=["latitude", "longitude", "acq_date"])
        except Exception:  # noqa: BLE001
            warnings.warn("live_nrt.csv unreadable — archive fires only")
    fires["acq_date"] = pd.to_datetime(fires["acq_date"])

    cities = load_cities()
    clat = cities["lat"].values; clon = cities["lon"].values
    mean_lat = float(np.median(clat))
    kx = 111.32 * np.cos(np.deg2rad(mean_lat)); ky = 110.57  # deg->km
    cxy = np.column_stack([clon * kx, clat * ky])

    wind_lookup = {}
    if wind_by_city is not None:
        wind_lookup = {(r.city_slug, r.date): r.wdir_mean
                       for r in wind_by_city.itertuples()}

    recs = []
    for day, grp in fires.groupby("acq_date"):
        fx = grp["longitude"].values * kx
        fy = grp["latitude"].values * ky
        frp = grp["frp"].values
        tree = cKDTree(np.column_stack([fx, fy]))
        for ci in range(len(cities)):
            slug = cities["city_slug"].iloc[ci]
            i500 = tree.query_ball_point(cxy[ci], 500.0)
            if not i500:
                continue
            i500 = np.asarray(i500)
            dx = fx[i500] - cxy[ci, 0]; dy = fy[ci * 0 + i500 * 0] if False else fy[i500] - cxy[ci, 1]
            dist = np.hypot(dx, dy)
            in300 = dist <= 300.0
            rec = {"city_slug": slug, "date": day,
                   "fire_cnt_500": int(len(i500)),
                   "fire_frp_500": float(frp[i500].sum()),
                   "fire_cnt_300": int(in300.sum()),
                   "fire_frp_300": float(frp[i500][in300].sum())}
            wd = wind_lookup.get((slug, day))
            if wd is not None and np.isfinite(wd):
                # bearing FROM city TO fire; upwind means fire is where wind comes FROM
                brng = np.rad2deg(np.arctan2(dx, dy)) % 360
                cone = np.abs(((brng - wd + 180) % 360) - 180) <= 22.5
                rec["fire_cnt_upwind"] = int((cone & in300).sum())
                rec["fire_frp_upwind"] = float(frp[i500][cone & in300].sum())
            recs.append(rec)
    res = pd.DataFrame(recs)
    res.to_parquet(out, index=False)
    return res


# ============================================================================
#  Calendar / static / GEE  (doc09 §3.7 / §3.9 / §3.8)
# ============================================================================
def load_calendar() -> pd.DataFrame:
    d = pd.read_csv(CAL_CSV, parse_dates=["date"])
    keep = ["date", "is_weekend", "is_national_holiday", "is_paddy_stubble_season",
            "is_wheat_stubble_season", "is_forest_fire_season", "diwali_day_offset",
            "is_diwali_window", "is_covid_lockdown", "doy_sin", "doy_cos",
            "dow_sin", "dow_cos"]
    d = d[[c for c in keep if c in d.columns]].copy()
    d["diwali_day_offset"] = d["diwali_day_offset"].fillna(99)  # sentinel outside window
    return d


def load_static() -> pd.DataFrame:
    dem = pd.read_csv(GEE_DIR / "aqi_static_dem.csv")
    nl = pd.read_csv(GEE_DIR / "aqi_static_nightlights.csv")
    vc_dem = "value" if "value" in dem.columns else "mean"
    vc_nl = "value" if "value" in nl.columns else "mean"
    dem = dem.rename(columns={vc_dem: "elevation_m"})[["city_slug", "elevation_m"]]
    nl = nl.rename(columns={vc_nl: "nightlights"})[["city_slug", "nightlights"]]
    return dem.merge(nl, on="city_slug", how="outer")


def load_gee_pollutant(name: str) -> pd.DataFrame | None:
    """Conditional satellite column — returns None (with a warning) if the
    re-export with the value column hasn't landed yet (doc08 finding #11)."""
    f = next(iter(sorted(glob.glob(str(GEE_DIR / f"aqi_{name}_*.csv")))), None)
    if f is None:
        return None
    d = pd.read_csv(f)
    vc = "value" if "value" in d.columns else ("mean" if "mean" in d.columns else None)
    if vc is None:
        warnings.warn(f"{Path(f).name}: no value column yet (doc08 §7) — skipping {name}")
        return None
    d["date"] = pd.to_datetime(d["date"])
    out = (d.groupby(["city_slug", "date"])[vc].mean()
             .reset_index().rename(columns={vc: f"sat_{name}"}))
    return out


if __name__ == "__main__":
    # smoke test on 3 cities
    for s in ["delhi", "mumbai", "kanpur"]:
        oa = clean_openaq_to_daily(s)
        print(f"{s}: openaq daily rows={0 if oa is None else len(oa)}, "
              f"pm25 median={np.nan if oa is None else oa['pm25'].median():.1f}")
