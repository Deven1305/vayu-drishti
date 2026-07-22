"""
predict_lib.py — the SINGLE canonical inference path.

Both the rigorous test suite (03_evaluate/test_model.py) AND the dashboard /
FastAPI backend import THIS module. That guarantees the accuracy the dashboard
shows is exactly the accuracy the tests measured — same features, same models,
same PM2.5->AQI conversion. No drift between "tested" and "served".

Public API:
    load_models()                       -> dict of per-lead XGB models
    forecast_row(feat_row, models)      -> per-lead pm25 + p10/p90 + AQI category
    forecast_city(slug, issue_date)     -> convenience: pull the row from TABLE-A
    list_available(slug)                -> which dates can be served for a city
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
aqi = load_module("01_preprocess/cpcb_aqi.py")

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "models" / "checkpoints"
LEADS = [1, 2, 3]


# ------------------------------------------------------------- model I/O ----
def _load(path: Path) -> xgb.XGBRegressor:
    m = xgb.XGBRegressor()
    m.load_model(path)
    return m


def load_models() -> dict:
    """Load the point + quantile models for every lead. Cached on the module."""
    models = {}
    for h in LEADS:
        models[h] = {
            "p50": _load(CKPT / f"xgb_pm25_t{h}.json"),
            "p10": _load(CKPT / f"xgb_pm25_t{h}_q10.json"),
            "p90": _load(CKPT / f"xgb_pm25_t{h}_q90.json"),
        }
    return models


def feature_list() -> list[str]:
    return yaml.safe_load((PROC / "features.yaml").read_text())["feature_columns"]


# --------------------------------------------------------- AQI from PM2.5 ---
def pm25_to_aqi(pm25: float) -> tuple[float, str]:
    """PM2.5-driven AQI (sub-index + bucket). In Indian cities PM2.5 is almost
    always the dominant sub-index, so this is a faithful AQI proxy from a
    PM2.5-only forecast; full multi-pollutant AQI is a drop-in once PM10/NO2/O3
    heads are added (they reuse cpcb_aqi.compute_aqi)."""
    si = aqi.sub_index("PM2.5", float(pm25)) if np.isfinite(pm25) else None
    if si is None:
        return float("nan"), "Unknown"
    return float(si), aqi._bucket(si)


# -------------------------------------------------------------- forecast ----
def forecast_row(feat_row: pd.DataFrame, models: dict, issue_date=None) -> dict:
    """
    Predict from ONE prepared feature row (must contain the features.yaml cols).
    Returns per-lead point + 80% interval + AQI category + the REAL calendar
    target date (issue_date + h days) — the dashboard payload.
    """
    feats = feature_list()
    X = feat_row[feats]
    issue = pd.Timestamp(issue_date) if issue_date is not None else None
    out = {"leads": {}}
    for h in LEADS:
        p50 = float(np.expm1(models[h]["p50"].predict(X)[0]))
        p10 = float(np.expm1(models[h]["p10"].predict(X)[0]))
        p90 = float(np.expm1(models[h]["p90"].predict(X)[0]))
        p10, p90 = min(p10, p50), max(p90, p50)          # enforce monotone band
        si, cat = pm25_to_aqi(p50)
        leaf = {"pm25": round(p50, 1), "pm25_p10": round(p10, 1),
                "pm25_p90": round(p90, 1), "aqi": round(si, 0), "aqi_category": cat}
        if issue is not None:
            tgt = issue + pd.Timedelta(days=h)
            leaf["target_date"] = str(tgt.date())
            leaf["target_label"] = tgt.strftime("%a %d %b")     # "Thu 17 Jul"
        out["leads"][f"+{h}d"] = leaf
    return out


def forecast_city(slug: str, issue_date: str | None = None,
                  models: dict | None = None) -> dict:
    """
    Convenience server call: fetch the feature row for (city, issue_date) from
    the precomputed TABLE-A and forecast. issue_date=None -> latest available.
    (Precomputed-serving is exactly doc03 §7.2's design: heavy work offline,
    the API just looks up + predicts in milliseconds.)
    """
    if models is None:
        models = load_models()
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    df = df[df["city_slug"] == slug].copy()
    if df.empty:
        return {"error": f"city '{slug}' not in TABLE-A"}
    df["date"] = pd.to_datetime(df["date"])
    if issue_date is not None:
        df = df[df["date"] <= pd.Timestamp(issue_date)]
    if df.empty:
        return {"error": f"no rows for {slug} on/before {issue_date}"}
    row = df.sort_values("date").iloc[[-1]]
    issue = row["date"].iloc[0]
    res = forecast_row(row, models, issue_date=issue)
    res["city_slug"] = slug
    res["issue_date"] = str(issue.date())
    res["issue_label"] = issue.strftime("%a %d %b %Y")
    # how fresh is this forecast relative to today? (honesty flag for the UI)
    age = (pd.Timestamp.now().normalize() - issue.normalize()).days
    res["data_age_days"] = int(age)
    res["is_live"] = bool(age <= 1)
    res["observed_pm25_today"] = round(float(row["pm25"].iloc[0]), 1) \
        if pd.notna(row["pm25"].iloc[0]) else None
    return res


def list_available(slug: str) -> dict:
    df = pd.read_parquet(PROC / "table_a_daily.parquet", columns=["city_slug", "date"])
    df = df[df["city_slug"] == slug]
    if df.empty:
        return {"city_slug": slug, "n": 0}
    return {"city_slug": slug, "n": int(len(df)),
            "first": str(pd.to_datetime(df['date']).min().date()),
            "last": str(pd.to_datetime(df['date']).max().date())}


if __name__ == "__main__":
    mdl = load_models()
    import json
    print(json.dumps(forecast_city("delhi", models=mdl), indent=2))
    print(json.dumps(forecast_city("mumbai", models=mdl), indent=2))
