"""
ML Baseline: XGBoost + Random Forest for AQI prediction.

Evaluation strategy (three CV modes):
  1. Random k-fold (optimistic, reported separately)
  2. Temporal — train 2020-2022, validate 2023 (headline number)
  3. GroupKFold by year-month (avoids temporal leakage within CV)

Run:
    python 02_models/ml_baseline.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.imports import load_module  # noqa: E402

PROC_DIR   = ROOT / "data" / "processed"
MODEL_DIR  = ROOT / "models" / "checkpoints"
OUTPUT_DIR = ROOT / "outputs" / "maps"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# -- metrics -------------------------------------------------------------------

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R, R², MAB, MB, NMSE, FB, FAC2, IOA."""
    eps = 1e-9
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
    # Index of Agreement (Willmott 1981)
    obs_mean = np.mean(y_true)
    ioa_denom = np.sum((np.abs(y_pred - obs_mean) + np.abs(y_true - obs_mean)) ** 2) + eps
    ioa  = float(1 - np.sum((y_pred - y_true) ** 2) / ioa_denom)
    return dict(RMSE=rmse, MAE=mae, R=r, R2=r2, MAB=mab, MB=mb,
                NMSE=nmse, FB=fb, FAC2=fac2, IOA=ioa)


def print_metrics(label: str, m: dict[str, float]) -> None:
    print(f"\n-- {label} --")
    for k, v in m.items():
        print(f"  {k:6s}: {v:.4f}")


# -- XGBoost -------------------------------------------------------------------

def build_xgb(device: str = "cuda") -> xgb.XGBRegressor:
    # Note: no xgb.core.is_gpu() check — just let XGB fall back to cpu if no GPU
    try:
        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            device=device,
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=42,
        )
    except Exception:
        model = xgb.XGBRegressor(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            early_stopping_rounds=50,
            eval_metric="rmse",
            random_state=42,
        )
    return model


# -- Random Forest -------------------------------------------------------------

def build_rf() -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=5,
        n_jobs=-1,
        random_state=42,
    )


# -- CV helpers ----------------------------------------------------------------

def _group_kfold_by_yearmonth(meta: pd.DataFrame, X: np.ndarray, y: np.ndarray,
                               model_fn, n_splits: int = 5) -> dict[str, float]:
    """GroupKFold grouped by year-month to avoid temporal leakage."""
    groups = meta["Date"].dt.to_period("M").astype(str)
    gkf    = GroupKFold(n_splits=n_splits)
    preds, trues = [], []
    for train_idx, val_idx in gkf.split(X, y, groups):
        m = model_fn()
        Xtr, Xval = X[train_idx], X[val_idx]
        ytr, yval = y[train_idx], y[val_idx]
        if hasattr(m, "early_stopping_rounds"):
            m.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
        else:
            m.fit(Xtr, ytr)
        preds.extend(m.predict(Xval).tolist())
        trues.extend(yval.tolist())
    return regression_metrics(np.array(trues), np.array(preds))


def _random_kfold(X: np.ndarray, y: np.ndarray, model_fn, k: int = 5) -> dict[str, float]:
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    preds, trues = [], []
    for train_idx, val_idx in kf.split(X):
        m = model_fn()
        Xtr, Xval = X[train_idx], X[val_idx]
        ytr, yval = y[train_idx], y[val_idx]
        if hasattr(m, "early_stopping_rounds"):
            m.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
        else:
            m.fit(Xtr, ytr)
        preds.extend(m.predict(Xval).tolist())
        trues.extend(yval.tolist())
    return regression_metrics(np.array(trues), np.array(preds))


# -- SHAP analysis -------------------------------------------------------------

def shap_analysis(model: xgb.XGBRegressor, X_train: np.ndarray,
                  feat_names: list[str]) -> None:
    print("\n[SHAP] Computing TreeSHAP importance...")
    explainer = shap.TreeExplainer(model)
    # Sample at most 2000 rows for speed
    idx = np.random.choice(len(X_train), min(2000, len(X_train)), replace=False)
    shap_vals = explainer.shap_values(X_train[idx])

    out = OUTPUT_DIR / "shap_summary.png"
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_train[idx], feature_names=feat_names,
                      show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"[SHAP] Summary plot -> {out}")

    mean_abs = np.abs(shap_vals).mean(axis=0)
    top = sorted(zip(feat_names, mean_abs), key=lambda x: -x[1])[:5]
    print("[SHAP] Top-5 features:", ", ".join(f"{n}({v:.2f})" for n, v in top))
    # Sanity check: if we have satellite features they should rank top after collocation
    expected = {"PM2.5", "PM10", "NO2", "NO2_col", "AOD", "PBLH", "f_RH", "pm25_phys"}
    top_names = {n for n, _ in top}
    if top_names & expected:
        print("[SHAP] [OK] Expected dominant features present")
    else:
        print("[SHAP] [WARN] None of the expected top features ranked – check collocation")


# -- main ----------------------------------------------------------------------

def main() -> None:
    # Load
    X    = np.load(PROC_DIR / "X_features.npy")
    y    = np.load(PROC_DIR / "y_aqi.npy")
    meta = pd.read_parquet(PROC_DIR / "meta.parquet")
    feat_meta = joblib.load(PROC_DIR / "feature_meta.pkl")
    feat_names: list[str] = feat_meta["feature_cols"]

    print(f"Loaded X={X.shape}, y={y.shape}")
    print(meta["split"].value_counts().to_string())

    # Temporal split
    train_mask = meta["split"] == "train"
    val_mask   = meta["split"] == "val"
    test_mask  = meta["split"] == "test"

    X_train, y_train = X[train_mask],  y[train_mask]
    X_val,   y_val   = X[val_mask],    y[val_mask]
    X_test,  y_test  = X[test_mask],   y[test_mask]
    meta_train = meta[train_mask].reset_index(drop=True)

    # -- XGBoost --------------------------------------------------------------
    print("\n=== XGBoost ===")
    xgb_model = build_xgb(device="cuda")
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )

    # GroupKFold CV (headline)
    xgb_gkf = _group_kfold_by_yearmonth(meta_train, X_train, y_train,
                                          lambda: build_xgb("cuda"))
    print_metrics("XGBoost GroupKFold (year-month)", xgb_gkf)

    # Random k-fold (reported separately — more optimistic)
    xgb_rkf = _random_kfold(X_train, y_train, lambda: build_xgb("cuda"))
    print_metrics("XGBoost Random-KFold (optimistic)", xgb_rkf)

    # Temporal holdout (2023)
    if val_mask.any():
        xgb_temp = regression_metrics(y_val, xgb_model.predict(X_val))
        print_metrics("XGBoost Temporal holdout 2023", xgb_temp)
        m = xgb_temp["R2"]
        if m < 0.60:
            print(f"[WARN] R²={m:.3f} < 0.60 — check collocation / feature pipeline")

    # CPCB historical test (2018-2019)
    if test_mask.any():
        xgb_cpcb = regression_metrics(y_test, xgb_model.predict(X_test))
        print_metrics("XGBoost CPCB validation (2018-2019)", xgb_cpcb)

    # Save
    joblib.dump(xgb_model, MODEL_DIR / "xgb_aqi.pkl")
    print(f"\n[OK] XGBoost saved -> {MODEL_DIR / 'xgb_aqi.pkl'}")

    # SHAP sanity
    shap_analysis(xgb_model, X_train, feat_names)

    # -- Random Forest ---------------------------------------------------------
    print("\n=== Random Forest ===")
    rf_model = build_rf()
    rf_model.fit(X_train, y_train)

    rf_gkf = _group_kfold_by_yearmonth(meta_train, X_train, y_train, build_rf)
    print_metrics("RF GroupKFold (year-month)", rf_gkf)

    if val_mask.any():
        rf_temp = regression_metrics(y_val, rf_model.predict(X_val))
        print_metrics("RF Temporal holdout 2023", rf_temp)

    if test_mask.any():
        rf_cpcb = regression_metrics(y_test, rf_model.predict(X_test))
        print_metrics("RF CPCB validation (2018-2019)", rf_cpcb)

    joblib.dump(rf_model, MODEL_DIR / "rf_aqi.pkl")
    print(f"[OK] RF saved -> {MODEL_DIR / 'rf_aqi.pkl'}")

    # -- comparison plot -------------------------------------------------------
    if val_mask.any():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, name, model in zip(axes, ["XGBoost", "Random Forest"],
                                   [xgb_model, rf_model]):
            pred = model.predict(X_val)
            ax.scatter(y_val, pred, alpha=0.3, s=10, color="steelblue")
            lim = [0, max(y_val.max(), pred.max())]
            ax.plot(lim, lim, "r--", lw=1)
            r2 = r2_score(y_val, pred)
            ax.set_title(f"{name}  R²={r2:.3f}")
            ax.set_xlabel("Observed AQI")
            ax.set_ylabel("Predicted AQI")
        plt.tight_layout()
        fig.savefig(OUTPUT_DIR / "ml_scatter_2023.png", dpi=150)
        plt.close()
        print(f"[OK] Scatter plot -> {OUTPUT_DIR / 'ml_scatter_2023.png'}")


if __name__ == "__main__":
    main()

