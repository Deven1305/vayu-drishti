"""
CPCB Validation — compare model predictions against CPCB ground truth.

Data sources (in priority order):
  1. OpenAQ v3 API  — export CPCB station hourly data, compute daily means
  2. Kaggle test split (2018-2019) already in data/processed/

Validation reports:
  - RMSE / MAE / R / R² / FAC2 / IOA
  - Breakdown BY SEASON (DJF / MAM / JJAS / ON)
  - AQI bucket confusion matrix
  - Prediction interval coverage (90% PI — calibration)
  - Scatter + residual plots

Run:
    python 03_evaluate/validate_cpcb.py --model xgb
    python 03_evaluate/validate_cpcb.py --model bilstm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.imports import load_module  # noqa: E402
_cpcb = load_module("01_preprocess/cpcb_aqi.py")
compute_aqi_dataframe = _cpcb.compute_aqi_dataframe
_bucket               = _cpcb._bucket

PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models" / "checkpoints"
OUTPUT_DIR = ROOT / "outputs" / "maps"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEASON_MAP = {12: "DJF", 1: "DJF", 2: "DJF",
              3: "MAM", 4: "MAM", 5: "MAM",
              6: "JJAS", 7: "JJAS", 8: "JJAS", 9: "JJAS",
              10: "ON", 11: "ON"}


# -- OpenAQ v3 downloader (for fresh CPCB 2023 data) -------------------------

def fetch_openaq_daily(country: str = "IN",
                       start: str = "2023-01-01",
                       end: str   = "2023-12-31",
                       api_key: str = "") -> pd.DataFrame:
    """
    Fetch hourly CPCB data from OpenAQ v3, enforce ≥16-valid-hours for daily means.

    Requires an OpenAQ v3 API key (free at openaq.org).
    Returns DataFrame with columns: [date, city, parameter, value_daily].
    Stubs synthetic data if blocked.
    """
    import requests

    base = "https://api.openaq.org/v3"
    headers = {"X-API-Key": api_key} if api_key else {}

    # Get Indian locations
    try:
        r = requests.get(f"{base}/locations",
                         params={"country": country, "limit": 500},
                         headers=headers, timeout=30)
        r.raise_for_status()
        locs = r.json().get("results", [])
        print(f"[OpenAQ] Found {len(locs)} Indian locations")
    except Exception as e:
        print(f"[OpenAQ] API failed ({e}) — using synthetic stub  # TODO: real data")
        return _synthetic_cpcb_2023()

    if not locs:
        return _synthetic_cpcb_2023()

    # Pull hourly measurements for each location (simplified batch approach)
    records = []
    for loc in locs[:50]:   # limit to 50 locations for speed
        loc_id = loc["id"]
        try:
            r2 = requests.get(
                f"{base}/sensors",
                params={"locations_id": loc_id, "limit": 20},
                headers=headers, timeout=15,
            )
            r2.raise_for_status()
            sensors = r2.json().get("results", [])
        except Exception:
            continue
        for sensor in sensors:
            param = sensor.get("parameter", {}).get("name", "")
            if param not in {"pm25", "pm10", "no2", "so2", "co", "o3"}:
                continue
            try:
                r3 = requests.get(
                    f"{base}/sensors/{sensor['id']}/hours",
                    params={"datetime_from": start, "datetime_to": end, "limit": 8760},
                    headers=headers, timeout=30,
                )
                r3.raise_for_status()
                hours = r3.json().get("results", [])
            except Exception:
                continue
            for h in hours:
                records.append({
                    "location_id": loc_id,
                    "city": loc.get("name", ""),
                    "lat":  loc.get("coordinates", {}).get("latitude"),
                    "lon":  loc.get("coordinates", {}).get("longitude"),
                    "datetime": h.get("period", {}).get("datetimeFrom", {}).get("utc"),
                    "parameter": param.upper().replace("PM25", "PM2.5"),
                    "value": h.get("summary", {}).get("mean"),
                })

    if not records:
        return _synthetic_cpcb_2023()

    df = pd.DataFrame(records)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    df["date"]     = df["datetime"].dt.date

    # ≥16-valid-hours rule
    hourly_counts = df.groupby(["location_id", "city", "date", "parameter"])["value"].count()
    valid_mask    = hourly_counts >= 16
    daily_mean    = df.groupby(["location_id", "city", "date", "parameter"])["value"].mean()
    daily_mean    = daily_mean[valid_mask].reset_index()
    daily_mean.rename(columns={"value": "value_daily"}, inplace=True)
    return daily_mean


def _synthetic_cpcb_2023() -> pd.DataFrame:
    """Synthetic CPCB-like data for 2023 when API is unavailable."""
    rng = np.random.default_rng(99)
    dates  = pd.date_range("2023-01-01", "2023-12-31", freq="D")
    cities = ["Delhi", "Mumbai", "Kolkata", "Chennai", "Bengaluru"]
    params = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]
    rows   = []
    for city in cities:
        for d in dates:
            for p in params:
                v = float(rng.lognormal(
                    {"PM2.5": 4.0, "PM10": 4.5, "NO2": 3.5,
                     "SO2": 2.5, "CO": 0.3, "O3": 3.2}[p], 0.5
                ))
                rows.append({"city": city, "date": d.date(), "parameter": p, "value_daily": v})
    df = pd.DataFrame(rows)
    print("[STUB] Synthetic CPCB 2023 data generated  # TODO: real OpenAQ pull")
    return df


# -- Metrics -------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    eps  = 1e-9
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(mean_absolute_error(y_true, y_pred))
    r2   = float(r2_score(y_true, y_pred))
    r    = float(np.corrcoef(y_true, y_pred)[0, 1])
    mb   = float(np.mean(y_pred - y_true))
    mab  = float(np.mean(np.abs(y_pred - y_true)))
    mean_obs  = np.mean(y_true) + eps
    mean_pred = np.mean(y_pred) + eps
    nmse = float(np.mean((y_pred - y_true) ** 2) / (mean_obs * mean_pred))
    fb   = float(2 * (mean_pred - mean_obs) / (mean_pred + mean_obs))
    fac2 = float(np.mean((y_pred / (y_true + eps) >= 0.5) & (y_pred / (y_true + eps) <= 2.0)))
    obs_mean = np.mean(y_true)
    ioa_denom = np.sum((np.abs(y_pred - obs_mean) + np.abs(y_true - obs_mean)) ** 2) + eps
    ioa  = float(1 - np.sum((y_pred - y_true) ** 2) / ioa_denom)
    return dict(RMSE=rmse, MAE=mae, R=r, R2=r2, MAB=mab, MB=mb, NMSE=nmse,
                FB=fb, FAC2=fac2, IOA=ioa)


def seasonal_breakdown(y_true: np.ndarray, y_pred: np.ndarray,
                       dates: pd.Series) -> pd.DataFrame:
    """Return metrics per season. Winter (DJF) weakest performance is expected."""
    months = pd.to_datetime(dates).dt.month
    rows   = []
    for season in ["DJF", "MAM", "JJAS", "ON"]:
        mask = np.array([SEASON_MAP[m] == season for m in months])
        if mask.sum() < 10:
            continue
        m = regression_metrics(y_true[mask], y_pred[mask])
        m["season"] = season
        m["n"]      = int(mask.sum())
        rows.append(m)
    return pd.DataFrame(rows).set_index("season")


# -- Load model and predict ----------------------------------------------------

def load_model_predict(model_name: str, X: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray | None]:
    """Returns (y_pred_mean, y_pred_std_or_None)."""
    import joblib

    if model_name == "xgb":
        import xgboost as xgb
        m = joblib.load(MODEL_DIR / "xgb_aqi.pkl")
        return m.predict(X), None

    if model_name == "rf":
        m = joblib.load(MODEL_DIR / "rf_aqi.pkl")
        return m.predict(X), None

    if model_name == "bilstm":
        import torch
        _dl_mod = load_module("02_models/dl_bilstm.py")
        BiLSTMAQI        = _dl_mod.BiLSTMAQI
        AQISequenceDataset = _dl_mod.AQISequenceDataset

        meta  = pd.read_parquet(PROC_DIR / "meta.parquet")
        n_features = X.shape[1]
        model = BiLSTMAQI(n_features=n_features)
        model.load_state_dict(torch.load(MODEL_DIR / "bilstm_best.pt",
                                         map_location="cpu"))

        # Build sequences for the test set
        test_mask = (meta["split"].isin(["val", "test"])).values
        test_meta = meta[test_mask].reset_index(drop=True)
        y_test    = np.load(PROC_DIR / "y_aqi.npy")[test_mask]

        from torch.utils.data import DataLoader
        ds     = AQISequenceDataset(X[test_mask], y_test, test_meta)
        loader = DataLoader(ds, batch_size=256, shuffle=False)

        device = torch.device("cpu")
        model.to(device)
        all_mean, all_std = [], []
        with torch.no_grad():
            for Xb, _ in loader:
                mn, sd = model.mc_predict(Xb.to(device), T=50)
                all_mean.append(mn.numpy())
                all_std.append(sd.numpy())
        return np.concatenate(all_mean), np.concatenate(all_std)

    raise ValueError(f"Unknown model: {model_name}")


# -- Main validation flow ------------------------------------------------------

def run_validation(model_name: str = "xgb",
                   openaq_key: str = "") -> None:
    X    = np.load(PROC_DIR / "X_features.npy")
    y    = np.load(PROC_DIR / "y_aqi.npy")
    meta = pd.read_parquet(PROC_DIR / "meta.parquet")

    # CPCB holdout: use test split (2018-2019) + optionally OpenAQ 2023
    test_mask = (meta["split"].isin(["val", "test"])).values
    X_test    = X[test_mask]
    y_test    = y[test_mask]
    meta_test = meta[test_mask].reset_index(drop=True)

    y_pred, y_std = load_model_predict(model_name, X_test)

    m_all = regression_metrics(y_test, y_pred)
    print(f"\n-- {model_name.upper()} CPCB Validation (all held-out) --")
    for k, v in m_all.items():
        print(f"  {k:6s}: {v:.4f}")

    # Seasonal
    seas = seasonal_breakdown(y_test, y_pred, meta_test["Date"])
    print(f"\n-- Seasonal breakdown ({model_name}) --")
    print(seas[["RMSE", "MAE", "R2", "n"]].to_string())
    seas.to_csv(OUTPUT_DIR / f"{model_name}_seasonal_metrics.csv")

    # AQI bucket confusion matrix
    obs_bucket  = [_bucket(v) for v in y_test]
    pred_bucket = [_bucket(v) for v in y_pred]
    labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    labels_present = sorted(set(obs_bucket) | set(pred_bucket),
                            key=lambda x: labels.index(x) if x in labels else 999)
    cm = confusion_matrix(obs_bucket, pred_bucket, labels=labels_present)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=labels_present)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{model_name.upper()} AQI Bucket Confusion Matrix")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_confusion_matrix.png", dpi=150)
    plt.close()
    print(f"[OK] Confusion matrix -> {OUTPUT_DIR / f'{model_name}_confusion_matrix.png'}")

    # Prediction interval coverage (BiLSTM MC-Dropout only)
    if y_std is not None:
        _pi_coverage_plot(y_test, y_pred, y_std, model_name)

    # Scatter
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_test, y_pred, alpha=0.3, s=8, color="teal")
    lim = [0, max(float(y_test.max()), float(y_pred.max()))]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_xlabel("CPCB Observed AQI")
    ax.set_ylabel("Predicted AQI")
    ax.set_title(f"{model_name.upper()} vs CPCB  R²={m_all['R2']:.3f}")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_cpcb_scatter.png", dpi=150)
    plt.close()
    print(f"[OK] CPCB scatter -> {OUTPUT_DIR / f'{model_name}_cpcb_scatter.png'}")

    # Optionally fetch fresh OpenAQ 2023 data
    if openaq_key:
        oaq = fetch_openaq_daily(api_key=openaq_key)
        print(f"[OpenAQ] 2023 records: {len(oaq)}")
        # TODO: collocate OpenAQ 2023 with model grid, recompute metrics


def _pi_coverage_plot(y_true: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray,
                      model_name: str) -> None:
    """90% PI coverage plot — does the 90% interval contain ~90% of observations?"""
    alphas = np.linspace(0.05, 0.95, 10)
    cov    = []
    for alpha in alphas:
        from scipy import stats
        z  = stats.norm.ppf(0.5 + alpha / 2)
        lo = y_mean - z * y_std
        hi = y_mean + z * y_std
        cov.append(float(np.mean((y_true >= lo) & (y_true <= hi))))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(alphas, cov, "o-", label="Observed")
    ax.plot([0, 1], [0, 1], "r--", label="Perfect")
    ax.set_xlabel("Nominal PI coverage")
    ax.set_ylabel("Actual coverage")
    ax.set_title(f"{model_name.upper()} Calibration")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{model_name}_pi_calibration.png", dpi=150)
    plt.close()
    print(f"[OK] PI calibration -> {OUTPUT_DIR / f'{model_name}_pi_calibration.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   default="xgb",
                        choices=["xgb", "rf", "bilstm"],
                        help="Model to validate")
    parser.add_argument("--openaq-key", default="",
                        help="OpenAQ v3 API key for fresh 2023 data")
    args = parser.parse_args()
    run_validation(model_name=args.model, openaq_key=args.openaq_key)

