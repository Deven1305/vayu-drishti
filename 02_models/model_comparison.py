"""
model_comparison.py — every viable model family for AQI/PM2.5 forecasting,
trained on the SAME table, SAME temporal split, SAME metrics, so the
"which model is best" question is answered by measurement, not opinion.

Families covered (all CPU, all installed in the `aqi` env):
  persistence      tomorrow = today (the bar every model must clear)
  elasticnet       linear baseline (L1+L2) — proves nonlinearity matters
  random_forest    bagged trees (sklearn)
  hist_gbdt        sklearn HistGradientBoosting — native-NaN boosted trees
  lightgbm         Microsoft LightGBM — leaf-wise boosted trees, native NaN
  xgboost          the production model's exact config (reference)
  ensemble         mean of {xgboost, lightgbm, hist_gbdt} predictions

Deliberately NOT here:
  BiLSTM / CNN-LSTM (02_models/dl_bilstm.py, cnn_lstm_model.py) — need torch,
  which is not installed in this env (≈2 GB + CUDA). Run them on Colab/Kaggle
  or `pip install torch` locally; doc 12 §6 explains why trees are expected to
  win at this tabular scale (Grinsztajn et al. 2022).
  CatBoost — not installed; expected within ±1-3% of LightGBM/XGBoost.

Protocol (identical to train_forecast.py):
  train ≤ 2025-06-30 · val = 2025-H2 (early stopping) · test = 2026+ (untouched)
  target = log1p(pm25 at t+h), inverted for metrics; skill = 1 − RMSE/RMSE_persistence.

Run:
    conda activate aqi
    python 02_models/model_comparison.py               # all leads, all models
    python 02_models/model_comparison.py --leads 1     # quick: +1d only
Outputs:
    outputs/model_comparison.json   (all numbers)
    outputs/model_comparison.md     (ready-to-paste ranking table)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"

TRAIN_END = "2025-06-30"
VAL_END = "2025-12-31"


# ----------------------------------------------------------------- metrics --
def _fin(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]


def rmse(a, b):
    a, b = _fin(a, b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")


def mae(a, b):
    a, b = _fin(a, b)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")


def r2(obs, pred):
    obs, pred = _fin(obs, pred)
    if len(obs) < 2:
        return float("nan")
    ss = np.sum((obs - pred) ** 2); st = np.sum((obs - obs.mean()) ** 2)
    return float(1 - ss / st) if st > 0 else float("nan")


def evaluate(pred, obs, persist):
    r = rmse(pred, obs)
    rp = rmse(persist, obs)
    return {"rmse": round(r, 2), "mae": round(mae(pred, obs), 2),
            "r2": round(r2(obs, pred), 3),
            "skill_vs_persistence": round(1 - r / rp, 3) if rp > 0 else None}


# ------------------------------------------------------------------- data ---
def load_split():
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    feats = yaml.safe_load((PROC / "features.yaml").read_text())["feature_columns"]
    df["date"] = pd.to_datetime(df["date"])
    tr = df["date"] <= TRAIN_END
    va = (df["date"] > TRAIN_END) & (df["date"] <= VAL_END)
    te = df["date"] > VAL_END
    return df, feats, tr, va, te


def xy(df, feats, mask, ycol):
    sub = df[mask].dropna(subset=[ycol, "pm25"])
    return sub[feats], np.log1p(sub[ycol].values), sub[ycol].values, sub["pm25"].values


# ------------------------------------------------------------------ models --
def make_imputed(model):
    """Wrap a NaN-intolerant model with median imputation (+ scaling for the
    linear model) — the honest way to include them in the comparison."""
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    return make_pipeline(SimpleImputer(strategy="median"), model)


def build_models(seed=42):
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    import lightgbm as lgb
    import xgboost as xgb

    return {
        "elasticnet": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000, random_state=seed)),
        "random_forest": make_imputed(RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.5,
            n_jobs=-1, random_state=seed)),
        "hist_gbdt": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05, max_depth=None, max_leaf_nodes=63,
            min_samples_leaf=20, early_stopping=True, validation_fraction=0.15,
            random_state=seed),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=20,
            random_state=seed, verbose=-1),
        "xgboost": xgb.XGBRegressor(   # the production config (train_forecast.py)
            max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, tree_method="hist", n_estimators=600,
            early_stopping_rounds=40, objective="reg:squarederror",
            eval_metric="rmse", random_state=seed),
    }


def fit_one(name, model, Xtr, ytr, Xva, yva):
    t0 = time.time()
    if name == "xgboost":
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    elif name == "lightgbm":
        import lightgbm as lgb
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)],
                  callbacks=[lgb.early_stopping(40, verbose=False)])
    else:
        model.fit(Xtr, ytr)
    return model, round(time.time() - t0, 1)


# -------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leads", nargs="*", type=int, default=[1, 2, 3])
    a = ap.parse_args()

    df, feats, tr, va, te = load_split()
    print(f"table: {len(df):,} rows · {df.city_slug.nunique()} cities · {len(feats)} features")
    print(f"split: train={tr.sum():,} val={va.sum():,} test={te.sum():,}\n")

    results = {"protocol": {"train_end": TRAIN_END, "val_end": VAL_END,
                            "target": "log1p(pm25 t+h)", "features": len(feats)},
               "leads": {}}

    for h in a.leads:
        ycol = f"y_pm25_t{h}"
        Xtr, ytr, _, _ = xy(df, feats, tr, ycol)
        Xva, yva, _, _ = xy(df, feats, va, ycol)
        Xte, _, obs_te, persist_te = xy(df, feats, te, ycol)
        print(f"=== +{h}d  (test n={len(obs_te):,}) ===")

        lead_res = {"persistence": evaluate(persist_te, obs_te, persist_te)}
        lead_res["persistence"]["train_seconds"] = 0.0
        preds = {}
        for name, model in build_models().items():
            try:
                model, secs = fit_one(name, model, Xtr, ytr, Xva, yva)
                p = np.expm1(model.predict(Xte))
                preds[name] = p
                lead_res[name] = evaluate(p, obs_te, persist_te)
                lead_res[name]["train_seconds"] = secs
                print(f"  {name:14} RMSE {lead_res[name]['rmse']:6.2f}  "
                      f"MAE {lead_res[name]['mae']:5.2f}  R² {lead_res[name]['r2']:.3f}  "
                      f"skill {lead_res[name]['skill_vs_persistence']:+.3f}  ({secs}s)")
            except Exception as e:  # noqa: BLE001 — one model failing must not kill the run
                lead_res[name] = {"error": f"{type(e).__name__}: {e}"}
                print(f"  {name:14} FAILED: {e}")

        ens = [preds[k] for k in ("xgboost", "lightgbm", "hist_gbdt") if k in preds]
        if len(ens) >= 2:
            p = np.mean(ens, axis=0)
            lead_res["ensemble_mean"] = evaluate(p, obs_te, persist_te)
            lead_res["ensemble_mean"]["train_seconds"] = 0.0
            print(f"  {'ensemble_mean':14} RMSE {lead_res['ensemble_mean']['rmse']:6.2f}  "
                  f"MAE {lead_res['ensemble_mean']['mae']:5.2f}  "
                  f"R² {lead_res['ensemble_mean']['r2']:.3f}  "
                  f"skill {lead_res['ensemble_mean']['skill_vs_persistence']:+.3f}")
        results["leads"][f"t{h}"] = lead_res
        print()

    OUT.mkdir(exist_ok=True)
    (OUT / "model_comparison.json").write_text(json.dumps(results, indent=2))

    # ranking table (by +1d test RMSE)
    lines = ["# Model comparison — untouched 2026 test, identical split/features",
             "", "| model | " + " | ".join(f"+{h}d RMSE / skill" for h in a.leads) + " | train s (+1d) |",
             "|---|" + "---|" * (len(a.leads) + 1)]
    names = [n for n in results["leads"][f"t{a.leads[0]}"] if "error" not in results["leads"][f"t{a.leads[0]}"][n]]
    names.sort(key=lambda n: results["leads"][f"t{a.leads[0]}"][n]["rmse"])
    for n in names:
        cells = []
        for h in a.leads:
            r = results["leads"][f"t{h}"].get(n, {})
            cells.append(f"{r.get('rmse','—')} / {r.get('skill_vs_persistence','—')}" if "rmse" in r else "—")
        secs = results["leads"][f"t{a.leads[0]}"][n].get("train_seconds", "—")
        lines.append(f"| {n} | " + " | ".join(cells) + f" | {secs} |")
    lines += ["", "DL (BiLSTM/CNN-LSTM): requires torch (not in this env) — see docstring & doc 12 §6."]
    (OUT / "model_comparison.md").write_text("\n".join(lines))
    print(f"-> {OUT / 'model_comparison.json'}\n-> {OUT / 'model_comparison.md'}")


if __name__ == "__main__":
    main()
