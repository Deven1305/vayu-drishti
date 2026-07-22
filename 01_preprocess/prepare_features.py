"""
Feature engineering for the Kaggle/CPCB AQI dataset.

Input : data/raw/kaggle_aqi/city_day.csv
Output: data/processed/X_features.npy   (N × n_features)
        data/processed/y_aqi.npy         (N,)
        data/processed/meta.parquet      (Date, City, AQI_computed, split)

Temporal split (NEVER random for headline numbers):
    train -> Date.year in {2020, 2021, 2022}
    val   -> Date.year == 2023
    test  -> Date.year in {2018, 2019}  (historical CPCB truth)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.imports import load_module

_dl  = load_module("00_download/download_kaggle_aqi.py")
_pre = load_module("01_preprocess/cpcb_aqi.py")

load_city_day         = _dl.load_city_day
RAW_DIR               = _dl.RAW_DIR
compute_aqi_dataframe = _pre.compute_aqi_dataframe

PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3",
                "NOx", "NH3", "Benzene", "Toluene", "Xylene"]
TARGET_COL   = "AQI_computed"


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    doy   = df["Date"].dt.dayofyear
    month = df["Date"].dt.month
    df["sin_doy"]      = np.sin(2 * np.pi * doy / 365)
    df["cos_doy"]      = np.cos(2 * np.pi * doy / 365)
    df["sin_month"]    = np.sin(2 * np.pi * month / 12)
    df["cos_month"]    = np.cos(2 * np.pi * month / 12)
    df["is_paddy_burn"] = ((month == 10) | (month == 11)).astype(float)
    df["is_wheat_burn"] = ((month == 4)  | (month == 5)).astype(float)
    return df


def _encode_city(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df   = df.copy()
    cats = pd.Categorical(df["City"])
    df["city_id"] = cats.codes.astype(float)
    return df, list(cats.categories)


def prepare(save: bool = True) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Load, engineer features, scale, and split.

    Returns (X, y, meta_df).
    """
    df = load_city_day(RAW_DIR)
    df = compute_aqi_dataframe(df)
    df = df.dropna(subset=[TARGET_COL])

    df = _add_time_features(df)
    df, city_cats = _encode_city(df)

    time_feats = ["sin_doy", "cos_doy", "sin_month", "cos_month",
                  "is_paddy_burn", "is_wheat_burn", "city_id"]
    all_feats  = FEATURE_COLS + time_feats

    for col in all_feats:
        if col not in df.columns:
            df[col] = np.nan
    n_nan = df[all_feats].isna().sum(axis=1)
    df    = df[n_nan <= 5].copy()
    for col in all_feats:
        df[col] = df[col].fillna(df[col].median())

    # Temporal split
    year = df["Date"].dt.year
    df["split"] = "train"
    df.loc[year == 2023,               "split"] = "val"
    df.loc[year.isin([2018, 2019]),    "split"] = "test"

    X = df[all_feats].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.float32)

    train_mask = (df["split"] == "train").values
    scaler = StandardScaler()
    X[train_mask]  = scaler.fit_transform(X[train_mask])
    if (~train_mask).any():
        X[~train_mask] = scaler.transform(X[~train_mask])

    meta = df[["Date", "City", TARGET_COL, "split"]].reset_index(drop=True)

    if save:
        np.save(PROC_DIR / "X_features.npy", X)
        np.save(PROC_DIR / "y_aqi.npy", y)
        meta.to_parquet(PROC_DIR / "meta.parquet", index=False)
        joblib.dump(scaler, PROC_DIR / "scaler.pkl")
        joblib.dump({"feature_cols": all_feats, "city_cats": city_cats},
                    PROC_DIR / "feature_meta.pkl")
        print(f"[OK] Saved X {X.shape}, y {y.shape}  -> {PROC_DIR}")

    return X, y, meta


if __name__ == "__main__":
    X, y, meta = prepare()
    print(meta["split"].value_counts())
    print(f"Feature matrix: {X.shape},  target range [{y.min():.0f}, {y.max():.0f}]")

