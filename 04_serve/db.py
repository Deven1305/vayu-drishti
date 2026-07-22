"""
db.py — PostgreSQL layer for the AQI platform.

Design note (no PostGIS on this box): the DB holds the TABULAR truth —
  * cities        (metadata + point lat/lon)
  * observations  (ground-truth daily pollutant concentrations, from TABLE-A)
  * predictions   (model forecast issued on day D for +1/+2/+3, with p10/p50/p90)
The map GEOMETRY (ward / district polygons) is served as GeoJSON straight from
datasets/04_landuse_activity — exactly how production GIS web apps split
"attributes in a DB, geometry in vector tiles/GeoJSON". Point queries use plain
lat/lon columns + btree indexes (fast enough at 121-city scale).

Tables let the frontend do the thing the user asked for: overlay the model's
PREDICTION (issued in the past for a future day) against the GROUND TRUTH that
later actually occurred — the honesty/accuracy story on a live chart.

Run:
    conda run -n aqi python 04_serve/db.py --init        # create schema
    conda run -n aqi python 04_serve/db.py --load        # cities + observations + predictions
    conda run -n aqi python 04_serve/db.py --check       # row counts + a sample join
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
pl = load_module("04_serve/predict_lib.py")

PROC = ROOT / "data" / "processed"


def _load_env() -> None:
    envf = ROOT / ".env"
    if envf.exists():
        for line in envf.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def engine():
    _load_env()
    url = os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL not set in .env")
    # SQLAlchemy wants the psycopg2 dialect prefix
    url = url.replace("postgresql://", "postgresql+psycopg2://")
    return create_engine(url, pool_pre_ping=True)


SCHEMA = """
CREATE TABLE IF NOT EXISTS cities (
    city_slug   TEXT PRIMARY KEY,
    city        TEXT,
    state       TEXT,
    lat         DOUBLE PRECISION,
    lon         DOUBLE PRECISION,
    tier        INTEGER
);

CREATE TABLE IF NOT EXISTS observations (
    city_slug   TEXT NOT NULL,
    obs_date    DATE NOT NULL,
    pm25        REAL, pm10 REAL, no2 REAL, so2 REAL, o3 REAL, co REAL,
    aqi         REAL,
    aqi_category TEXT,
    PRIMARY KEY (city_slug, obs_date)
);
CREATE INDEX IF NOT EXISTS idx_obs_date ON observations (obs_date);

CREATE TABLE IF NOT EXISTS predictions (
    city_slug   TEXT NOT NULL,
    issue_date  DATE NOT NULL,
    lead_days   SMALLINT NOT NULL,           -- 1,2,3
    target_date DATE NOT NULL,               -- issue_date + lead_days
    pm25_p50    REAL, pm25_p10 REAL, pm25_p90 REAL,
    aqi         REAL,
    aqi_category TEXT,
    PRIMARY KEY (city_slug, issue_date, lead_days)
);
CREATE INDEX IF NOT EXISTS idx_pred_target ON predictions (city_slug, target_date);
"""


def init():
    eng = engine()
    with eng.begin() as c:
        for stmt in SCHEMA.strip().split(";\n"):
            if stmt.strip():
                c.execute(text(stmt))
    print("[init] schema created (cities, observations, predictions)")


def _to_cat_series(pm25: pd.Series) -> tuple[pd.Series, pd.Series]:
    si = pm25.apply(lambda c: pl.aqi.sub_index("PM2.5", c) if pd.notna(c) else np.nan)
    cat = si.apply(lambda s: pl.aqi._bucket(s) if pd.notna(s) else "Unknown")
    return si, cat


def load():
    eng = engine()

    # ---- observations (ground truth from TABLE-A) ----
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    obs_cols = ["city_slug", "date", "pm25", "pm10", "no2", "so2", "o3", "co"]
    have = [c for c in obs_cols if c in df.columns]
    obs = df[have].rename(columns={"date": "obs_date"}).copy()
    si, cat = _to_cat_series(obs["pm25"])
    obs["aqi"] = si.round(0); obs["aqi_category"] = cat
    obs = obs.dropna(subset=["pm25"]).drop_duplicates(["city_slug", "obs_date"], keep="last")

    # ---- cities (+ robust "recent AQI" that survives stuck-sensor faults) ----
    # For each city: clip the last 21 days to the city's own long-term 95th
    # percentile (kills fault spikes like a sensor stuck at 500 in a clean city
    # — its p95 is low so the spike is capped), then take the median.
    cities = pd.read_csv(ROOT.parent / "datasets" / "00_reference" / "india_cities.csv")
    cities = cities[["city_slug", "city", "state", "lat", "lon", "tier"]].copy()
    rec = {}
    for slug, g in obs.sort_values("obs_date").groupby("city_slug"):
        pm = g["pm25"].astype(float)
        p95 = pm.quantile(0.95)
        recent = pm.tail(21).clip(upper=p95)
        val = float(recent.median()) if len(recent) else np.nan
        si_r = pl.aqi.sub_index("PM2.5", val) if np.isfinite(val) else np.nan
        rec[slug] = (round(val, 1) if np.isfinite(val) else None,
                     round(si_r, 0) if pd.notna(si_r) else None,
                     pl.aqi._bucket(si_r) if pd.notna(si_r) else "Unknown")
    cities["recent_pm25"] = cities["city_slug"].map(lambda s: rec.get(s, (None,)*3)[0])
    cities["recent_aqi"] = cities["city_slug"].map(lambda s: rec.get(s, (None,)*3)[1])
    cities["recent_category"] = cities["city_slug"].map(lambda s: rec.get(s, (None, None, "Unknown"))[2])
    cities.to_sql("cities", eng, if_exists="replace", index=False)  # replace -> adds recent cols
    print(f"[load] cities: {len(cities)} (with robust recent AQI)")
    with eng.begin() as c:
        c.execute(text("TRUNCATE observations"))
    obs.to_sql("observations", eng, if_exists="append", index=False, chunksize=5000, method="multi")
    print(f"[load] observations: {len(obs):,}")

    # ---- predictions (batch-run the model over EVERY city-day) ----
    models = pl.load_models()
    feats = pl.feature_list()
    preds = []
    for h in pl.LEADS:
        X = df[feats]
        p50 = np.expm1(models[h]["p50"].predict(X))
        p10 = np.expm1(models[h]["p10"].predict(X))
        p90 = np.expm1(models[h]["p90"].predict(X))
        p10 = np.minimum(p10, p50); p90 = np.maximum(p90, p50)
        si_p = pd.Series(p50).apply(lambda c: pl.aqi.sub_index("PM2.5", c) if np.isfinite(c) else np.nan)
        cat_p = si_p.apply(lambda s: pl.aqi._bucket(s) if pd.notna(s) else "Unknown")
        block = pd.DataFrame({
            "city_slug": df["city_slug"].values,
            "issue_date": df["date"].values,
            "lead_days": h,
            "target_date": (df["date"] + pd.Timedelta(days=h)).values,
            "pm25_p50": np.round(p50, 1), "pm25_p10": np.round(p10, 1),
            "pm25_p90": np.round(p90, 1),
            "aqi": si_p.round(0).values, "aqi_category": cat_p.values,
        })
        preds.append(block)
    allpred = pd.concat(preds, ignore_index=True).drop_duplicates(
        ["city_slug", "issue_date", "lead_days"], keep="last")
    with eng.begin() as c:
        c.execute(text("TRUNCATE predictions"))
    allpred.to_sql("predictions", eng, if_exists="append", index=False,
                   chunksize=5000, method="multi")
    print(f"[load] predictions: {len(allpred):,}  ({len(pl.LEADS)} leads x city-days)")


def check():
    eng = engine()
    with eng.connect() as c:
        for t in ["cities", "observations", "predictions"]:
            n = c.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
            print(f"  {t}: {n:,}")
        # sample: prediction vs ground truth for Delhi +1d
        q = text("""
            SELECT p.issue_date, p.target_date, p.pm25_p50 AS pred,
                   o.pm25 AS actual, p.aqi_category AS pred_cat, o.aqi_category AS actual_cat
            FROM predictions p
            JOIN observations o
              ON o.city_slug = p.city_slug AND o.obs_date = p.target_date
            WHERE p.city_slug='delhi' AND p.lead_days=1
            ORDER BY p.issue_date DESC LIMIT 5
        """)
        print("\n  Delhi +1d  (pred vs actual, latest 5 matched days):")
        for r in c.execute(q):
            print(f"    issued {r.issue_date} -> {r.target_date}: "
                  f"pred {r.pred:.0f} ({r.pred_cat}) | actual {r.actual:.0f} ({r.actual_cat})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.init: init()
    if a.load: load()
    if a.check: check()
    if not (a.init or a.load or a.check):
        init(); load(); check()
