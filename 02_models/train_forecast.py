"""
train_forecast.py — the model ladder on TABLE-A (daily, all-India).
Implements RUNG 0 (baselines) -> RUNG 1 (minimal XGB) -> RUNG 2 (full XGB +
quantiles), with the doc-09 §6 validation protocol: temporal split, skill vs
persistence, seasonal breakdown, and leave-one-city-out (LOSO).

Targets are FUTURE pm25 at +1/+2/+3 days; trained on log1p(pm25) (doc08 #3).

Outputs:
    models/checkpoints/xgb_pm25_t{h}.json         (rung-2 point model per lead)
    models/checkpoints/xgb_pm25_t{h}_q{10,90}.json (quantile heads)
    outputs/metrics.json                          (every number, versioned)
    outputs/maps/skill_by_lead.png, pred_scatter_t1.png

Run:
    conda run -n aqi python 02_models/train_forecast.py            # full
    conda run -n aqi python 02_models/train_forecast.py --quick    # skip Optuna+LOSO
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
lib = load_module("01_preprocess/pipeline_lib.py")

PROC = ROOT / "data" / "processed"
CKPT = ROOT / "models" / "checkpoints"; CKPT.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "outputs"; (OUT / "maps").mkdir(parents=True, exist_ok=True)

LEADS = [1, 2, 3]
# temporal split (doc09 §6.1)
TRAIN_END = "2025-06-30"
VAL_END = "2025-12-31"     # val = 2025-07..12 (a full winter held out); test = 2026+


# ------------------------------------------------------------- metrics ------
def _fin(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return a[m], b[m]
def _rmse(a, b):
    a, b = _fin(a, b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else float("nan")
def _mae(a, b):
    a, b = _fin(a, b)
    return float(np.mean(np.abs(a - b))) if len(a) else float("nan")
def _r2(a, b):
    a, b = _fin(a, b)
    if len(a) < 2: return float("nan")
    ss = np.sum((a - b) ** 2); st = np.sum((a - a.mean()) ** 2)
    return float(1 - ss / st) if st > 0 else float("nan")


def season_of(dt: pd.Series) -> pd.Series:
    m = dt.dt.month
    return np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8, 9])],
                     ["DJF", "MAM", "JJAS"], default="ON")


# --------------------------------------------------------- data loading -----
def load_table():
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    contract = yaml.safe_load((PROC / "features.yaml").read_text())
    feats = contract["feature_columns"]
    df["date"] = pd.to_datetime(df["date"])
    df["season"] = season_of(df["date"])
    return df, feats


def split_masks(df):
    tr = df["date"] <= TRAIN_END
    va = (df["date"] > TRAIN_END) & (df["date"] <= VAL_END)
    te = df["date"] > VAL_END
    return tr, va, te


# ------------------------------------------------------- RUNG 0 baselines ---
def rung0(df, tr, va, te):
    """persistence, city-month climatology, CAMS point forecast."""
    res = {}
    clim = (df[tr].groupby(["city_slug", df[tr]["date"].dt.month])["pm25"]
              .mean().rename("clim").reset_index())
    clim.columns = ["city_slug", "month", "clim"]
    dd = df.copy(); dd["month"] = dd["date"].dt.month
    dd = dd.merge(clim, on=["city_slug", "month"], how="left")
    for h in LEADS:
        y = f"y_pm25_t{h}"
        for split_name, mask in [("val", va), ("test", te)]:
            sub = dd[mask].dropna(subset=[y])
            if len(sub) < 30:
                continue
            b = {}
            b["persistence"] = {"rmse": _rmse(sub["pm25"].values, sub[y].values),
                                "mae": _mae(sub["pm25"].values, sub[y].values)}
            b["climatology"] = {"rmse": _rmse(sub["clim"].values, sub[y].values),
                                "mae": _mae(sub["clim"].values, sub[y].values)}
            if "cams_pm25" in sub.columns and sub["cams_pm25"].notna().sum() > 30:
                s2 = sub.dropna(subset=["cams_pm25"])
                b["cams"] = {"rmse": _rmse(s2["cams_pm25"].values, s2[y].values),
                             "mae": _mae(s2["cams_pm25"].values, s2[y].values)}
            res[f"t{h}_{split_name}"] = b
    return res


# ------------------------------------------------------------ XGB helpers ---
def xgb_params(quantile: float | None = None, device: str = "cpu"):
    p = dict(max_depth=7, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
             min_child_weight=5, tree_method="hist", device=device,
             n_estimators=600, early_stopping_rounds=40, random_state=42)
    if quantile is not None:
        p.update(objective="reg:quantileerror", quantile_alpha=quantile)
    else:
        p.update(objective="reg:squarederror", eval_metric="rmse")
    return p


def fit_lead(df, feats, tr, va, h, quantile=None, device="cpu"):
    """Train one XGB model for lead h on log1p(target). Returns (model, val_idx)."""
    y = f"y_pm25_t{h}"
    tr_sub = df[tr].dropna(subset=[y])
    va_sub = df[va].dropna(subset=[y])
    Xtr, ytr = tr_sub[feats], np.log1p(tr_sub[y].values)
    Xva, yva = va_sub[feats], np.log1p(va_sub[y].values)
    m = xgb.XGBRegressor(**xgb_params(quantile, device))
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m


def predict_lead(m, df, feats, mask):
    return np.expm1(m.predict(df[mask][feats]))


# -------------------------------------------------------- rung 1 & 2 --------
MINIMAL = None  # set at runtime


def evaluate(df, m, feats, mask, h):
    y = f"y_pm25_t{h}"
    sub = df[mask].dropna(subset=[y, "pm25"]).copy()   # need persistence source too
    pred = np.expm1(m.predict(sub[feats]))
    obs = sub[y].values
    persist = sub["pm25"].values
    rmse = _rmse(pred, obs)
    rmse_p = _rmse(persist, obs)
    out = {"rmse": rmse, "mae": _mae(pred, obs), "r2": _r2(obs, pred),
           "bias": float(np.mean(pred - obs)),
           "rmse_persistence": rmse_p,
           "skill_vs_persistence": float(1 - rmse / rmse_p) if rmse_p > 0 else float("nan"),
           "n": int(len(sub))}
    # seasonal
    seas = {}
    for s, g in sub.groupby("season"):
        p2 = np.expm1(m.predict(g[feats])); o2 = g[y].values
        seas[s] = {"rmse": _rmse(p2, o2), "skill": float(1 - _rmse(p2, o2) / (_rmse(g["pm25"].values, o2) + 1e-9)), "n": int(len(g))}
    out["by_season"] = seas
    return out, sub, pred, obs


def loso(df, feats, h, device="cpu"):
    """Leave-one-CITY-out: hold each city fully out, predict its series."""
    cities = df["city_slug"].unique()
    y = f"y_pm25_t{h}"
    r2s, skills = [], []
    for c in cities:
        tr = (df["city_slug"] != c) & (df["date"] <= VAL_END)
        te = (df["city_slug"] == c) & (df["date"] <= VAL_END)
        tr_sub = df[tr].dropna(subset=[y]); te_sub = df[te].dropna(subset=[y])
        if len(te_sub) < 40 or len(tr_sub) < 500:
            continue
        m = xgb.XGBRegressor(**{**xgb_params(device=device), "early_stopping_rounds": None,
                                "n_estimators": 300})
        m.fit(tr_sub[feats], np.log1p(tr_sub[y].values), verbose=False)
        pred = np.expm1(m.predict(te_sub[feats])); obs = te_sub[y].values
        r2s.append(_r2(obs, pred))
        skills.append(1 - _rmse(pred, obs) / (_rmse(te_sub["pm25"].values, obs) + 1e-9))
    return {"median_r2": float(np.nanmedian(r2s)) if r2s else None,
            "median_skill": float(np.nanmedian(skills)) if skills else None,
            "n_cities": len(r2s)}


# ---------------------------------------------------------------- main ------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="skip LOSO")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args()

    df, feats = load_table()
    tr, va, te = split_masks(df)
    print(f"table: {len(df):,} rows, {df['city_slug'].nunique()} cities, {len(feats)} feats")
    print(f"split: train={tr.sum():,}  val={va.sum():,}  test={te.sum():,}")

    metrics = {"data": {"rows": int(len(df)), "cities": int(df["city_slug"].nunique()),
                        "features": len(feats),
                        "span": [str(df['date'].min().date()), str(df['date'].max().date())]},
               "rung0_baselines": rung0(df, tr, va, te),
               "rung1": {}, "rung2": {}, "loso": {}}

    # minimal feature set for RUNG 1 (AR + calendar + current met) — doc03 §4.2
    minimal = [c for c in feats if c.startswith(("pm25_lag", "pm25_roll", "pm25_same"))
               or c in ["blh_mean", "vent_mean", "ws_mean", "t2m_mean", "rh_mean",
                        "sp_mean", "precip_sum", "cloud_mean", "doy_sin", "doy_cos",
                        "dow_sin", "dow_cos", "is_weekend", "is_diwali_window",
                        "is_paddy_stubble_season"]]
    minimal = [c for c in minimal if c in feats]

    print("\n=== RUNG 1 (minimal features) ===")
    for h in LEADS:
        m = fit_lead(df, minimal, tr, va, h, device=args.device)
        ev, *_ = evaluate(df, m, minimal, va, h)
        metrics["rung1"][f"t{h}_val"] = ev
        print(f"  +{h}d val: RMSE={ev['rmse']:.1f}  skill={ev['skill_vs_persistence']:+.3f}  R2={ev['r2']:.3f}")

    print("\n=== RUNG 2 (full features + quantiles) ===")
    scatter = None
    for h in LEADS:
        m = fit_lead(df, feats, tr, va, h, device=args.device)
        ev_v, sub, pred, obs = evaluate(df, m, feats, va, h)
        ev_t, *_ = evaluate(df, m, feats, te, h) if te.sum() > 30 else (ev_v, None, None, None)
        metrics["rung2"][f"t{h}_val"] = ev_v
        if te.sum() > 30:
            metrics["rung2"][f"t{h}_test"] = ev_t
        # quantile heads
        mq10 = fit_lead(df, feats, tr, va, h, quantile=0.1, device=args.device)
        mq90 = fit_lead(df, feats, tr, va, h, quantile=0.9, device=args.device)
        m.save_model(CKPT / f"xgb_pm25_t{h}.json")
        mq10.save_model(CKPT / f"xgb_pm25_t{h}_q10.json")
        mq90.save_model(CKPT / f"xgb_pm25_t{h}_q90.json")
        print(f"  +{h}d val: RMSE={ev_v['rmse']:.1f}  skill={ev_v['skill_vs_persistence']:+.3f}"
              f"  R2={ev_v['r2']:.3f}  seasons={{" +
              ", ".join(f"{s}:{d['skill']:+.2f}" for s, d in ev_v['by_season'].items()) + "}")
        if h == 1:
            scatter = (obs, pred)

    if not args.quick and df["city_slug"].nunique() >= 5:
        print("\n=== LOSO (leave-one-city-out) ===")
        for h in LEADS:
            metrics["loso"][f"t{h}"] = loso(df, feats, h, device=args.device)
            print(f"  +{h}d: median R2={metrics['loso'][f't{h}']['median_r2']}, "
                  f"median skill={metrics['loso'][f't{h}']['median_skill']}, "
                  f"cities={metrics['loso'][f't{h}']['n_cities']}")

    # ---- figures ----
    if scatter is not None:
        obs, pred = scatter
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter(obs, pred, s=6, alpha=0.3, color="#c0392b")
        lim = [0, np.nanpercentile(obs, 99)]
        ax.plot(lim, lim, "k--", lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("observed PM2.5 (+1d)"); ax.set_ylabel("predicted")
        ax.set_title(f"RUNG 2 +1d  R2={metrics['rung2']['t1_val']['r2']:.2f}")
        fig.tight_layout(); fig.savefig(OUT / "maps" / "pred_scatter_t1.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.arange(len(LEADS))
    r1 = [metrics["rung1"][f"t{h}_val"]["skill_vs_persistence"] for h in LEADS]
    r2 = [metrics["rung2"][f"t{h}_val"]["skill_vs_persistence"] for h in LEADS]
    ax.bar(xs - 0.2, r1, 0.4, label="Rung 1 (minimal)", color="#7f8c8d")
    ax.bar(xs + 0.2, r2, 0.4, label="Rung 2 (full)", color="#c0392b")
    ax.axhline(0, color="k", lw=0.8); ax.axhline(0.10, color="g", ls=":", label="gate 0.10")
    ax.set_xticks(xs); ax.set_xticklabels([f"+{h}d" for h in LEADS])
    ax.set_ylabel("skill vs persistence"); ax.set_title("Forecast skill by lead"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "maps" / "skill_by_lead.png", dpi=140); plt.close(fig)

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nmetrics -> {OUT / 'metrics.json'}")
    print(f"figures -> {OUT / 'maps'}")


if __name__ == "__main__":
    main()
