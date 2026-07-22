"""
test_model.py — RIGOROUS accuracy audit of the trained PM2.5 forecast models
on the UNTOUCHED test set (2026-01 -> latest). Nothing here was seen in
training or validation, so these numbers are what the dashboard will really
deliver.

Checks (per lead +1/+2/+3 day):
  1. Point accuracy      RMSE, MAE, R2, bias, skill vs persistence
  2. AQI category        6-class confusion, exact acc, within-1-category acc, macro-F1
  3. Health alerts       "Poor or worse" (AQI>200) precision / recall / F1
  4. Uncertainty calib   80% interval coverage (PICP, target 0.80) + mean width
  5. Per-city            skill/RMSE distribution, best & worst cities
  6. Per-season          DJF/MAM/JJAS/ON

Uses the SAME models the dashboard serves (04_serve/predict_lib.load_models),
so tested accuracy == served accuracy.

Run:
    conda run -n aqi python 03_evaluate/test_model.py
Outputs:
    outputs/test_report.json
    outputs/maps/test_confusion_t1.png, test_calibration.png,
                 test_percity_skill.png, test_alert_pr.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402
pl = load_module("04_serve/predict_lib.py")
aqi = load_module("01_preprocess/cpcb_aqi.py")

PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"; (OUT / "maps").mkdir(parents=True, exist_ok=True)
LEADS = [1, 2, 3]
TEST_START = "2026-01-01"
CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CAT_IDX = {c: i for i, c in enumerate(CATS)}


# ---- BLAS-safe metric helpers ----
def _fin(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b); return a[m], b[m]
def rmse(a, b): a, b = _fin(a, b); return float(np.sqrt(np.mean((a-b)**2))) if len(a) else np.nan
def mae(a, b): a, b = _fin(a, b); return float(np.mean(np.abs(a-b))) if len(a) else np.nan
def r2(a, b):
    a, b = _fin(a, b)
    if len(a) < 2: return np.nan
    ss = np.sum((a-b)**2); st = np.sum((a-a.mean())**2)
    return float(1-ss/st) if st > 0 else np.nan


_si_vec = np.vectorize(lambda c: aqi.sub_index("PM2.5", c) if np.isfinite(c) else np.nan)
def to_cat(pm25):
    si = _si_vec(np.asarray(pm25, float))
    return np.array([aqi._bucket(s) for s in si]), si


def main():
    df = pd.read_parquet(PROC / "table_a_daily.parquet")
    df["date"] = pd.to_datetime(df["date"])
    feats = pl.feature_list()
    models = pl.load_models()

    test = df[df["date"] >= TEST_START].copy()
    m = df["date"]
    test["season"] = np.select(
        [test["date"].dt.month.isin([12,1,2]), test["date"].dt.month.isin([3,4,5]),
         test["date"].dt.month.isin([6,7,8,9])], ["DJF","MAM","JJAS"], default="ON")
    print(f"TEST set: {len(test):,} rows, {test['city_slug'].nunique()} cities, "
          f"{test['date'].min().date()}..{test['date'].max().date()}")

    report = {"test_window": [TEST_START, str(test['date'].max().date())],
              "n_rows": int(len(test)), "n_cities": int(test['city_slug'].nunique()),
              "leads": {}}

    fig_saved = {}
    for h in LEADS:
        y = f"y_pm25_t{h}"
        sub = test.dropna(subset=[y, "pm25"]).copy()
        pred = np.expm1(models[h]["p50"].predict(sub[feats]))
        p10 = np.expm1(models[h]["p10"].predict(sub[feats]))
        p90 = np.expm1(models[h]["p90"].predict(sub[feats]))
        p10 = np.minimum(p10, pred); p90 = np.maximum(p90, pred)
        obs = sub[y].values
        persist = sub["pm25"].values

        # 1. point
        rp = rmse(persist, obs)
        point = {"rmse": rmse(pred, obs), "mae": mae(pred, obs), "r2": r2(obs, pred),
                 "bias": float(np.nanmean(pred-obs)), "rmse_persistence": rp,
                 "skill_vs_persistence": float(1-rmse(pred,obs)/rp) if rp>0 else np.nan,
                 "n": int(len(sub))}

        # 2. category
        pc, _ = to_cat(pred); oc, _ = to_cat(obs)
        pi = np.array([CAT_IDX.get(c, -1) for c in pc])
        oi = np.array([CAT_IDX.get(c, -1) for c in oc])
        ok = (pi >= 0) & (oi >= 0)
        pi, oi = pi[ok], oi[ok]
        exact = float(np.mean(pi == oi))
        within1 = float(np.mean(np.abs(pi - oi) <= 1))
        conf = np.zeros((6, 6), int)
        for a, b in zip(oi, pi):
            conf[a, b] += 1
        # macro-F1
        f1s = []
        for c in range(6):
            tp = conf[c, c]; fp = conf[:, c].sum()-tp; fn = conf[c, :].sum()-tp
            prec = tp/(tp+fp) if tp+fp else 0; rec = tp/(tp+fn) if tp+fn else 0
            f1s.append(2*prec*rec/(prec+rec) if prec+rec else 0)
        category = {"exact_acc": exact, "within1_acc": within1,
                    "macro_f1": float(np.mean(f1s))}

        # 3. alert: Poor or worse == category index >= 3 (AQI>200)
        pa = pi >= 3; oa = oi >= 3
        tp = int((pa & oa).sum()); fp = int((pa & ~oa).sum()); fn = int((~pa & oa).sum())
        prec = tp/(tp+fp) if tp+fp else np.nan
        rec = tp/(tp+fn) if tp+fn else np.nan
        alert = {"precision": prec, "recall": rec,
                 "f1": float(2*prec*rec/(prec+rec)) if (prec and rec) else np.nan,
                 "n_alert_days_obs": int(oa.sum())}
        # 3b. health-alert operating point: warn off the UPPER quantile (p90).
        # For health warnings a missed severe day is far costlier than a false
        # alarm, so alert if there is a meaningful CHANCE of exceedance.
        p90_cat, _ = to_cat(p90)
        pa_hi = (np.array([CAT_IDX.get(c, -1) for c in p90_cat])[ok] >= 3)
        tph = int((pa_hi & oa).sum()); fph = int((pa_hi & ~oa).sum()); fnh = int((~pa_hi & oa).sum())
        prec_h = tph/(tph+fph) if tph+fph else np.nan
        rec_h = tph/(tph+fnh) if tph+fnh else np.nan
        alert_p90 = {"precision": prec_h, "recall": rec_h,
                     "f1": float(2*prec_h*rec_h/(prec_h+rec_h)) if (prec_h and rec_h) else np.nan}

        # 4. calibration of 80% interval
        cover = float(np.mean((obs >= p10) & (obs <= p90)))
        calib = {"picp_80": cover, "target": 0.80,
                 "mean_interval_width": float(np.mean(p90-p10))}

        # 5. per-city
        sub = sub.assign(pred=pred, obs=obs, persist=persist)
        rows = []
        for c, g in sub.groupby("city_slug"):
            if len(g) < 20:
                continue
            rc = rmse(g["persist"], g["obs"])
            rows.append({"city": c, "rmse": rmse(g["pred"], g["obs"]),
                         "skill": float(1-rmse(g["pred"],g["obs"])/rc) if rc>0 else np.nan,
                         "n": len(g)})
        pc_df = pd.DataFrame(rows).sort_values("skill")
        percity = {"n_cities": len(pc_df),
                   "median_skill": float(pc_df["skill"].median()),
                   "worst5": pc_df.head(5)[["city","skill"]].round(3).to_dict("records"),
                   "best5": pc_df.tail(5)[["city","skill"]].round(3).to_dict("records")}

        # 6. per-season
        seas = {}
        for s, g in sub.groupby("season"):
            rc = rmse(g["persist"], g["obs"])
            seas[s] = {"rmse": rmse(g["pred"], g["obs"]),
                       "skill": float(1-rmse(g["pred"],g["obs"])/rc) if rc>0 else np.nan,
                       "n": int(len(g))}

        report["leads"][f"t{h}"] = {"point": point, "category": category,
                                    "alert_median": alert, "alert_p90": alert_p90,
                                    "calibration": calib,
                                    "per_city": percity, "per_season": seas}
        print(f"\n+{h}d  RMSE={point['rmse']:.1f}  R2={point['r2']:.2f}  "
              f"skill={point['skill_vs_persistence']:+.3f}  cat_within1={within1:.2f}  "
              f"alert(med)P/R={alert['precision']:.2f}/{alert['recall']:.2f}  "
              f"alert(p90)P/R={alert_p90['precision']:.2f}/{alert_p90['recall']:.2f}  "
              f"PICP80={cover:.2f}")

        # ---- figures for +1d ----
        if h == 1:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            cn = conf / conf.sum(axis=1, keepdims=True).clip(min=1)
            im = ax.imshow(cn, cmap="Reds", vmin=0, vmax=1)
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(CATS, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(CATS, fontsize=7)
            ax.set_xlabel("predicted"); ax.set_ylabel("observed")
            ax.set_title(f"+1d AQI-category confusion (row-normalised)\nexact={exact:.2f} within-1={within1:.2f}")
            for a in range(6):
                for b in range(6):
                    if conf[a,b]:
                        ax.text(b, a, conf[a,b], ha="center", va="center",
                                fontsize=6, color="black" if cn[a,b]<0.5 else "white")
            plt.colorbar(im, ax=ax, fraction=0.046)
            fig.tight_layout(); fig.savefig(OUT/"maps"/"test_confusion_t1.png", dpi=140); plt.close(fig)
            fig_saved["confusion"] = 1

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(pc_df["skill"].dropna(), bins=25, color="#c0392b")
            ax.axvline(0, color="k", ls="--"); ax.axvline(pc_df["skill"].median(), color="g",
                       label=f"median {pc_df['skill'].median():+.2f}")
            ax.set_xlabel("+1d skill vs persistence (per city)"); ax.set_ylabel("cities")
            ax.set_title("Per-city forecast skill on 2026 test set"); ax.legend()
            fig.tight_layout(); fig.savefig(OUT/"maps"/"test_percity_skill.png", dpi=140); plt.close(fig)

    # calibration across leads
    fig, ax = plt.subplots(figsize=(5, 4))
    xs = [f"+{h}d" for h in LEADS]
    picp = [report["leads"][f"t{h}"]["calibration"]["picp_80"] for h in LEADS]
    ax.bar(xs, picp, color="#2980b9"); ax.axhline(0.80, color="g", ls="--", label="target 0.80")
    ax.set_ylim(0, 1); ax.set_ylabel("80% interval coverage (PICP)")
    ax.set_title("Uncertainty calibration on test set"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"maps"/"test_calibration.png", dpi=140); plt.close(fig)

    # overall verdict
    v = report["leads"]["t1"]
    report["verdict"] = {
        "point_ok": bool(v["point"]["r2"] > 0.5 and v["point"]["skill_vs_persistence"] > 0),
        "category_ok": bool(v["category"]["within1_acc"] > 0.85),
        "alerts_usable_p90": bool((v["alert_p90"]["recall"] or 0) > 0.6),
        "calibration_ok": bool(abs(v["calibration"]["picp_80"] - 0.80) < 0.12),
    }
    (OUT / "test_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nVERDICT: {report['verdict']}")
    print(f"report -> {OUT/'test_report.json'}")
    print(f"figures -> {OUT/'maps'}")


if __name__ == "__main__":
    main()
