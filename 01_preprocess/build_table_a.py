"""
build_table_a.py — assemble TABLE-A (daily, all-India) per 09_MODEL_TRAINING_PLAN
§5.1. One row per (city, date); targets are FUTURE pm25 at +1/+2/+3 days.

Output:
    data/processed/table_a_daily.parquet
    data/processed/features.yaml          (the feature contract)

Run:
    conda run -n aqi python 01_preprocess/build_table_a.py            # all cities
    conda run -n aqi python 01_preprocess/build_table_a.py --cities delhi mumbai kanpur
    conda run -n aqi python 01_preprocess/build_table_a.py --no-fire  # skip fire cache (fast)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.imports import load_module  # noqa: E402

lib = load_module("01_preprocess/pipeline_lib.py")

TARGET = "pm25"
LEADS = [1, 2, 3]                      # +1/+2/+3 day forecasts
AR_LAGS = [1, 2, 3, 7, 14]            # autoregressive history of the target
ROLL_WINDOWS = [3, 7]


def _add_autoregressive(df: pd.DataFrame) -> pd.DataFrame:
    """Lags/rollings of the target — computed per city, strictly on PAST values."""
    df = df.sort_values("date").copy()
    s = df[TARGET]
    for k in AR_LAGS:
        df[f"pm25_lag{k}"] = s.shift(k)
    for w in ROLL_WINDOWS:
        df[f"pm25_roll{w}_mean"] = s.shift(1).rolling(w).mean()   # shift(1) FIRST -> no leak
        df[f"pm25_roll{w}_max"] = s.shift(1).rolling(w).max()
    df["pm25_same_dow_lastweek"] = s.shift(7)
    # other pollutants' current value (known at issue time) as weak predictors
    for p in ["pm10", "no2", "o3"]:
        if p in df.columns:
            df[f"{p}_lag1"] = df[p].shift(1)
    return df


# met known at the TARGET day — at inference these come from the GFS/Open-Meteo
# forecast (all of t+1/t+2/t+3 are known at issue time T). Training uses observed
# met as the "perfect-prog" proxy for the forecast (doc03 §4.2 "forecast-met at
# lead time"; the small optimism vs real GFS error is stated openly).
FUTURE_MET = ["blh_mean", "vent_mean", "ws_mean", "precip_sum", "rh_mean",
              "t2m_mean", "cloud_mean", "wdir_sin", "wdir_cos", "sp_mean"]


def _add_future_met(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    for h in LEADS:
        for v in FUTURE_MET:
            if v in df.columns:
                df[f"fmet_{v}_t{h}"] = df[v].shift(-h)
    return df


def _add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("date").copy()
    for h in LEADS:
        df[f"y_pm25_t{h}"] = df[TARGET].shift(-h)      # pull FUTURE value as label
        # persistence baseline label helper: value at issue day (t) is pm25 itself
    return df


def build_city(slug: str, cams: bool, fire: pd.DataFrame | None,
               static: pd.DataFrame, calendar: pd.DataFrame,
               blh_fill: pd.DataFrame, gee: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    oa = lib.clean_openaq_to_daily(slug)
    if oa is None or oa[TARGET].notna().sum() < 60:      # need enough target days
        return None
    met = lib.load_met_daily(slug, blh_fill)
    df = oa.merge(met.drop(columns=["city_slug"]), on="date", how="left") if met is not None else oa
    if cams:
        cm = lib.load_cams_daily(slug)
        if cm is not None:
            df = df.merge(cm.drop(columns=["city_slug"]), on="date", how="left")
    if fire is not None and len(fire):
        ff = fire[fire["city_slug"] == slug].drop(columns=["city_slug"])
        df = df.merge(ff, on="date", how="left")
        fire_cols = [c for c in ff.columns if c != "date"]
        df[fire_cols] = df[fire_cols].fillna(0)          # no fire = true zero (doc09 §3.6)
    df = df.merge(calendar, on="date", how="left")
    for name, g in gee.items():
        gg = g[g["city_slug"] == slug].drop(columns=["city_slug"]).copy()
        if len(gg):
            gg[f"sat_{name}"] = gg[f"sat_{name}"].shift(1)   # lag-1 satellite (doc09 §3.8)
            df = df.merge(gg, on="date", how="left")
    # static (constant per city)
    st = static[static["city_slug"] == slug]
    for c in ["elevation_m", "nightlights"]:
        df[c] = float(st[c].iloc[0]) if len(st) and pd.notna(st[c].iloc[0]) else np.nan

    df = _add_autoregressive(df)
    df = _add_future_met(df)
    df = _add_targets(df)
    df["city_slug"] = slug
    return df


def leakage_test(df: pd.DataFrame, feat_cols: list[str]) -> None:
    """
    Shuffle-future test: if we corrupt the targets' time order within a city,
    a feature must NOT predict them. Here we assert the mechanical guarantee:
    no feature column is a pure copy of any future target column.
    """
    for h in LEADS:
        y = f"y_pm25_t{h}"
        for c in feat_cols:
            if df[[c, y]].dropna().shape[0] > 100:
                same = np.array_equal(df[c].values, df[y].values, equal_nan=True)
                assert not same, f"LEAK: feature {c} identical to target {y}"
    # explicit: current pm25 must equal the persistence source, targets must be FUTURE
    sub = df.dropna(subset=["pm25", "y_pm25_t1"]).head(200)
    if len(sub) > 10:
        assert not np.allclose(sub["pm25"], sub["y_pm25_t1"]), \
            "target t1 must differ from issue-day pm25 (else it's not a forecast)"
    print("  [leakage test] passed")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cities", nargs="*", default=None)
    ap.add_argument("--no-fire", action="store_true")
    ap.add_argument("--no-cams", action="store_true")
    args = ap.parse_args()

    cities = lib.load_cities()
    slugs = args.cities or cities["city_slug"].tolist()

    print("[1/5] BLH-fill cache (ERA5, 2024-H1) ...")
    blh_fill = lib.build_blh_fill_cache()
    print(f"      blh_fill rows={len(blh_fill):,}")

    print("[2/5] static + calendar + GEE ...")
    static = lib.load_static()
    calendar = lib.load_calendar()
    gee = {}
    for name in ["hcho", "no2", "so2", "co", "aer_ai", "o3"]:
        g = lib.load_gee_pollutant(name)
        if g is not None:
            gee[name] = g
    print(f"      GEE satellite columns available: {list(gee) or 'NONE (re-export pending)'}")

    fire = None
    if not args.no_fire:
        print("[3/5] fire-feature cache (FIRMS VIIRS, cKDTree/day) — first run is slow ...")
        # need per-city daily wind dir for the cone; build a quick lookup first
        wind_rows = []
        for s in slugs:
            m = lib.load_met_daily(s, blh_fill)
            if m is not None:
                wind_rows.append(m[["city_slug", "date", "wdir_mean"]])
        wind_by_city = pd.concat(wind_rows, ignore_index=True) if wind_rows else None
        fire = lib.build_fire_features(wind_by_city)
        print(f"      fire rows={len(fire):,}")
    else:
        print("[3/5] fire cache SKIPPED (--no-fire)")

    print(f"[4/5] building per-city tables for {len(slugs)} cities ...")
    frames = []
    for i, s in enumerate(slugs, 1):
        try:
            df = build_city(s, cams=not args.no_cams, fire=fire, static=static,
                            calendar=calendar, blh_fill=blh_fill, gee=gee)
        except Exception as e:  # noqa: BLE001
            print(f"      ! {s}: {type(e).__name__}: {e}")
            continue
        if df is not None:
            frames.append(df)
        if i % 20 == 0:
            print(f"      {i}/{len(slugs)} done")
    table = pd.concat(frames, ignore_index=True)

    # drop rows without at least one target
    tcols = [f"y_pm25_t{h}" for h in LEADS]
    table = table[table[tcols].notna().any(axis=1)].reset_index(drop=True)

    id_cols = ["city_slug", "date"]
    target_cols = tcols
    feat_cols = [c for c in table.columns
                 if c not in id_cols + target_cols and table[c].dtype != object]
    leakage_test(table, feat_cols)

    out = lib.PROC / "table_a_daily.parquet"
    table.to_parquet(out, index=False)
    contract = {
        "target": TARGET, "leads_days": LEADS,
        "n_rows": int(len(table)), "n_cities": int(table["city_slug"].nunique()),
        "date_min": str(table["date"].min().date()),
        "date_max": str(table["date"].max().date()),
        "feature_columns": feat_cols,
        "target_columns": target_cols,
        "satellite_available": list(gee),
    }
    (lib.PROC / "features.yaml").write_text(yaml.safe_dump(contract, sort_keys=False))
    print(f"\n[5/5] WROTE {out}")
    print(f"      rows={len(table):,}  cities={table['city_slug'].nunique()}  "
          f"features={len(feat_cols)}  span={contract['date_min']}..{contract['date_max']}")
    print(f"      feature list -> {lib.PROC / 'features.yaml'}")


if __name__ == "__main__":
    main()
