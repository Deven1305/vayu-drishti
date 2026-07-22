"""
EDA REPORT GENERATOR — runs the full exploratory analysis over datasets/ and
saves every figure to aqi_hcho_india/eda_figures/ plus all computed statistics
to eda_figures/eda_stats.txt. 08_EDA_REPORT.md references these outputs.

Run (must be the activated aqi env — BLAS DLLs):
    conda activate aqi
    python 03_evaluate/eda_report.py

Design notes:
  * every section is wrapped in try/except -> one bad dataset never kills the run
  * correlations are computed with a manual element-wise Pearson (avoids the
    np.corrcoef BLAS hard-crash seen when the env isn't activated)
  * figures are 150 dpi PNG, matplotlib Agg backend (no display needed)
"""

from __future__ import annotations

import glob
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = REPO.parent / "datasets"
FIG = REPO / "eda_figures"
FIG.mkdir(exist_ok=True)
STATS: dict = {}

plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.titlesize": 11, "axes.labelsize": 10})


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """BLAS-free Pearson r on already-aligned float arrays."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok].astype(float), b[ok].astype(float)
    if len(a) < 10 or a.std() == 0 or b.std() == 0:
        return float("nan")
    am, bm = a.mean(), b.mean()
    return float(((a - am) * (b - bm)).sum()
                 / np.sqrt(((a - am) ** 2).sum() * ((b - bm) ** 2).sum()))


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {name}")


def section(title):
    def deco(fn):
        def wrapper():
            print(f"\n=== {title} ===")
            try:
                fn()
            except Exception:  # noqa: BLE001
                print(f"  !! SECTION FAILED: {title}")
                traceback.print_exc()
                STATS[f"FAILED_{title}"] = traceback.format_exc().splitlines()[-1]
        return wrapper
    return deco


# ---------------------------------------------------------------- OpenAQ ----
def load_openaq_city(slug: str) -> pd.DataFrame | None:
    p = DATA / "01_ground_truth" / "openaq" / f"{slug}_openaq_days.parquet"
    if not p.exists():
        return None
    d = pd.read_parquet(p, columns=["parameter", "datetime_utc", "value", "location_id"])
    d["date"] = pd.to_datetime(d["datetime_utc"].astype(str).str.slice(0, 10))
    return d


def openaq_city_daily_pm25(slug: str) -> pd.Series | None:
    d = load_openaq_city(slug)
    if d is None:
        return None
    pm = d[d.parameter == "pm25"]
    if pm.empty:
        return None
    # city daily = median across stations (robust to a single bad station)
    s = pm.groupby("date")["value"].median()
    return s[(s > 0) & (s < 2000)]


@section("1. OpenAQ inventory & multi-city ranking")
def s1():
    files = sorted(glob.glob(str(DATA / "01_ground_truth" / "openaq" / "*_openaq_days.parquet")))
    STATS["openaq_city_files"] = len(files)
    rows = []
    for f in files:
        slug = Path(f).name.replace("_openaq_days.parquet", "")
        d = pd.read_parquet(f, columns=["parameter", "value", "location_id"])
        rows.append({
            "city": slug, "rows": len(d),
            "stations": d["location_id"].nunique(),
            "params": d["parameter"].nunique(),
            "pm25_mean": d.loc[d.parameter == "pm25", "value"].median(),
        })
    inv = pd.DataFrame(rows)
    STATS["openaq_total_rows"] = int(inv["rows"].sum())
    STATS["openaq_total_stations"] = int(inv["stations"].sum())
    inv.to_csv(FIG / "openaq_inventory.csv", index=False)

    top = inv.dropna(subset=["pm25_mean"]).nlargest(20, "pm25_mean")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["city"][::-1], top["pm25_mean"][::-1], color="#c0392b")
    ax.axvline(40, color="k", ls="--", lw=1, label="NAAQS annual (40)")
    ax.axvline(5, color="g", ls=":", lw=1, label="WHO guideline (5)")
    ax.set_xlabel("median daily PM2.5 (ug/m3, 2022-2026)")
    ax.set_title("Top-20 most polluted cities (OpenAQ/CPCB ground truth)")
    ax.legend()
    save(fig, "fig01_top20_cities_pm25.png")
    STATS["top5_polluted"] = top.head(5)[["city", "pm25_mean"]].round(1).to_dict("records")


@section("2. Delhi PM2.5 time series + seasonality + distribution")
def s2():
    s = openaq_city_daily_pm25("delhi")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(s.index, s.values, lw=0.6, color="#34495e")
    ax.plot(s.index, s.rolling(30, center=True).mean(), lw=1.8, color="#c0392b",
            label="30-day rolling mean")
    ax.set_ylabel("PM2.5 ug/m3"); ax.legend()
    ax.set_title(f"Delhi daily PM2.5 (city median across stations), {s.index.min():%Y-%m} to {s.index.max():%Y-%m}")
    save(fig, "fig02_delhi_pm25_timeseries.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    dfm = pd.DataFrame({"v": s.values, "m": s.index.month})
    dfm.boxplot(column="v", by="m", ax=ax, showfliers=False)
    ax.set_xlabel("month"); ax.set_ylabel("PM2.5 ug/m3")
    ax.set_title("Delhi PM2.5 monthly climatology (winter spike)"); plt.suptitle("")
    save(fig, "fig03_delhi_monthly_climatology.png")
    STATS["delhi_monthly_mean"] = dfm.groupby("m")["v"].mean().round(0).to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].hist(s.values, bins=60, color="#7f8c8d")
    axes[0].set_title(f"raw PM2.5 (skew={pd.Series(s.values).skew():.1f})")
    axes[1].hist(np.log1p(s.values), bins=60, color="#27ae60")
    axes[1].set_title(f"log1p PM2.5 (skew={pd.Series(np.log1p(s.values)).skew():.1f})")
    for a in axes: a.set_ylabel("days")
    save(fig, "fig04_pm25_distribution_log_transform.png")
    STATS["delhi_pm25_skew_raw"] = round(float(pd.Series(s.values).skew()), 2)
    STATS["delhi_pm25_skew_log"] = round(float(pd.Series(np.log1p(s.values)).skew()), 2)


@section("3. OpenAQ parameter coverage matrix (what pollutants where)")
def s3():
    files = sorted(glob.glob(str(DATA / "01_ground_truth" / "openaq" / "*_openaq_days.parquet")))
    cover = {}
    for f in files:
        slug = Path(f).name.replace("_openaq_days.parquet", "")
        d = pd.read_parquet(f, columns=["parameter"])
        cover[slug] = d["parameter"].value_counts().to_dict()
    cm = pd.DataFrame(cover).T.fillna(0)
    cm = cm.reindex(columns=["pm25", "pm10", "no2", "so2", "o3", "co"]).fillna(0)
    STATS["param_coverage_cities"] = {p: int((cm[p] > 0).sum()) for p in cm.columns}
    frac = (cm > 0).mean().round(2).to_dict()
    STATS["param_coverage_frac"] = frac
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(list(frac.keys()), [v * 100 for v in frac.values()], color="#2980b9")
    ax.set_ylabel("% of 123 cities with data")
    ax.set_title("Pollutant availability across OpenAQ cities")
    save(fig, "fig05_param_coverage.png")


@section("4. CPCB 15-min Delhi: diurnal profile + completeness")
def s4():
    files = glob.glob(str(DATA / "01_ground_truth" / "cpcb_ccr" / "delhi" / "*_clean.parquet"))
    STATS["cpcb_delhi_station_files"] = len(files)
    frames = []
    for f in files[:60]:
        d = pd.read_parquet(f, columns=["datetime", "PM2.5", "station"])
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["hour"] = pd.to_datetime(d["datetime"]).dt.hour
    d["month"] = pd.to_datetime(d["datetime"]).dt.month
    win = d[d.month.isin([11, 12, 1])]
    smr = d[d.month.isin([6, 7, 8])]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(win.groupby("hour")["PM2.5"].mean(), "o-", color="#c0392b", label="winter (NDJ)")
    ax.plot(smr.groupby("hour")["PM2.5"].mean(), "s-", color="#27ae60", label="monsoon (JJA)")
    ax.set_xlabel("hour of day (IST)"); ax.set_ylabel("PM2.5 ug/m3"); ax.legend()
    ax.set_title("Delhi diurnal PM2.5 cycle from CPCB 15-min data (morning+evening peaks)")
    save(fig, "fig06_cpcb_diurnal_cycle.png")
    comp = d.groupby("station")["PM2.5"].apply(lambda x: x.notna().mean())
    STATS["cpcb_delhi_completeness_median"] = round(float(comp.median()), 3)
    STATS["cpcb_delhi_rows"] = int(len(d))


@section("5. CPCB-vs-OpenAQ cross-check (ground-truth agreement)")
def s5():
    cc = pd.read_csv(DATA / "01_ground_truth" / "cpcb_ccr" / "_crosscheck_vs_openaq.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(cc["corr_r"], bins=20, color="#8e44ad")
    ax.axvline(cc["corr_r"].median(), color="k", ls="--",
               label=f"median r = {cc['corr_r'].median():.2f}")
    ax.set_xlabel("daily PM2.5 correlation (CPCB station vs OpenAQ city)")
    ax.set_ylabel("stations"); ax.legend()
    ax.set_title(f"Two independent ground-truth routes agree (n={len(cc)} stations)")
    save(fig, "fig07_crosscheck_corr_hist.png")
    STATS["crosscheck_median_r"] = round(float(cc["corr_r"].median()), 3)
    STATS["crosscheck_n"] = int(len(cc))


@section("6. Meteorology: BLH seasonality, the 2024-H1 gap, BLH-vs-PM2.5")
def s6():
    met = pd.read_csv(DATA / "03_meteorology" / "open_meteo" / "archive_met" / "delhi_met.csv",
                      parse_dates=["time"])
    met["date"] = met["time"].dt.floor("D").dt.tz_localize(None)
    met["ym"] = met["time"].dt.to_period("M").astype(str)
    miss = met.groupby("ym")["boundary_layer_height"].apply(lambda x: x.isna().mean() * 100)
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.bar(miss.index, miss.values, color="#e67e22")
    ax.set_ylabel("% BLH missing"); ax.set_title("Open-Meteo BLH missingness by month — the 2024-H1 gap (fill from ERA5)")
    ax.set_xticks(range(0, len(miss), 6)); ax.set_xticklabels(miss.index[::6], rotation=45)
    save(fig, "fig08_blh_gap_2024H1.png")
    STATS["blh_gap_months"] = {k: round(v) for k, v in miss[miss > 50].to_dict().items()}

    daily = met.groupby("date").agg(
        blh=("boundary_layer_height", "mean"),
        ws=("wind_speed_10m", "mean"), t2m=("temperature_2m", "mean"),
        rh=("relative_humidity_2m", "mean"), prec=("precipitation", "sum")).reset_index()
    pm = openaq_city_daily_pm25("delhi").rename("pm25")
    m = daily.merge(pm, left_on="date", right_index=True).dropna(subset=["pm25"])
    m["vent"] = m["blh"] * m["ws"]
    win = m[m.date.dt.month.isin([11, 12, 1, 2])]
    r_blh = pearson(win["blh"].to_numpy(), win["pm25"].to_numpy())
    STATS["winter_r_blh_pm25"] = round(r_blh, 3)
    STATS["winter_r_vent_pm25"] = round(pearson(win["vent"].to_numpy(), win["pm25"].to_numpy()), 3)

    fig, ax = plt.subplots(figsize=(7, 4))
    q = pd.qcut(win["blh"], 8, duplicates="drop")
    grp = win.groupby(q, observed=True)["pm25"]
    centers = [iv.mid for iv in grp.mean().index]
    ax.errorbar(centers, grp.mean().values, yerr=grp.std().values, fmt="o-", color="#c0392b")
    ax.set_xlabel("boundary layer height (m)"); ax.set_ylabel("PM2.5 ug/m3")
    ax.set_title(f"Winter Delhi: shallow boundary layer -> high PM2.5 (r={r_blh:.2f})")
    save(fig, "fig09_blh_vs_pm25_winter.png")


@section("7. FIRMS fires: seasonality + fire->PM2.5 lag correlation")
def s7():
    f = DATA / "02_satellite" / "firms_fires" / "archive" / \
        "firms_viirs_snpp_sp_india_2020-09-01_to_2026-07-09.csv"
    d = pd.read_csv(f, usecols=["latitude", "longitude", "acq_date", "frp"])
    d["acq_date"] = pd.to_datetime(d["acq_date"])
    STATS["firms_total_detections"] = int(len(d))
    monthly = d.groupby(d["acq_date"].dt.to_period("M")).size()
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.bar(monthly.index.astype(str), monthly.values, color="#d35400")
    ax.set_xticks(range(0, len(monthly), 6))
    ax.set_xticklabels(monthly.index.astype(str)[::6], rotation=45)
    ax.set_ylabel("fire detections / month")
    ax.set_title("VIIRS fire detections over India — Oct-Nov paddy + Mar-May forest/wheat peaks")
    save(fig, "fig10_fire_seasonality.png")

    # Punjab-Haryana upwind box vs Delhi PM2.5, Oct-Nov lagged correlation
    igp = d[(d.latitude.between(29, 32)) & (d.longitude.between(74, 77))]
    fires = igp.groupby(igp["acq_date"].dt.floor("D")).size().rename("fires")
    pm = openaq_city_daily_pm25("delhi").rename("pm25")
    j = pd.concat([fires, pm], axis=1).dropna()
    j = j[j.index.month.isin([10, 11])]
    lags, rs = range(0, 6), []
    for L in lags:
        rs.append(pearson(j["fires"].shift(L).to_numpy(), j["pm25"].to_numpy()))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(list(lags), rs, color="#c0392b")
    ax.set_xlabel("lag (days): fires today -> PM2.5 in +N days")
    ax.set_ylabel("Pearson r"); ax.set_title(
        f"Punjab-Haryana fires vs Delhi PM2.5, Oct-Nov (n={len(j)} days)")
    save(fig, "fig11_fire_pm25_lag.png")
    STATS["fire_pm25_lag_r"] = {int(l): round(r, 3) for l, r in zip(lags, rs)}


@section("8. Diwali event study (calendar feature justification)")
def s8():
    pm = openaq_city_daily_pm25("delhi")
    diwali = ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-21"]
    mats = []
    for d0 in diwali:
        t0 = pd.Timestamp(d0)
        w = pm.reindex(pd.date_range(t0 - pd.Timedelta(days=7), t0 + pd.Timedelta(days=7)))
        if w.notna().sum() > 8:
            mats.append(w.values)
    arr = np.nanmean(np.vstack(mats), axis=0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(-7, 8), arr, "o-", color="#8e44ad")
    ax.axvline(0, color="k", ls="--", label="Diwali")
    ax.set_xlabel("days from Diwali"); ax.set_ylabel("PM2.5 ug/m3"); ax.legend()
    ax.set_title(f"Delhi PM2.5 around Diwali (mean of {len(mats)} years)")
    save(fig, "fig12_diwali_event_study.png")
    STATS["diwali_day0_vs_minus7"] = f"{arr[7]:.0f} vs {arr[0]:.0f} ug/m3"


@section("9. Merged feature snapshot: what correlates with PM2.5 (Delhi daily)")
def s9():
    met = pd.read_csv(DATA / "03_meteorology" / "open_meteo" / "archive_met" / "delhi_met.csv",
                      parse_dates=["time"])
    met["date"] = met["time"].dt.floor("D").dt.tz_localize(None)
    daily = met.groupby("date").agg(
        blh=("boundary_layer_height", "mean"), ws=("wind_speed_10m", "mean"),
        wdir=("wind_direction_10m", "mean"), t2m=("temperature_2m", "mean"),
        rh=("relative_humidity_2m", "mean"), sp=("surface_pressure", "mean"),
        prec=("precipitation", "sum"), cloud=("cloud_cover", "mean"))
    aq = pd.read_csv(DATA / "03_meteorology" / "open_meteo" / "archive_air_quality" / "delhi_aq.csv",
                     parse_dates=["time"])
    aq["date"] = aq["time"].dt.floor("D").dt.tz_localize(None)
    aqd = aq.groupby("date").agg(cams_pm25=("pm2_5", "mean"), cams_aod=("aerosol_optical_depth", "mean"),
                                 cams_dust=("dust", "mean"))
    f = DATA / "02_satellite" / "firms_fires" / "archive" / \
        "firms_viirs_snpp_sp_india_2020-09-01_to_2026-07-09.csv"
    fd = pd.read_csv(f, usecols=["latitude", "longitude", "acq_date"])
    fd["acq_date"] = pd.to_datetime(fd["acq_date"])
    igp = fd[(fd.latitude.between(28, 32)) & (fd.longitude.between(73, 78))]
    fires = igp.groupby(igp["acq_date"].dt.floor("D")).size().rename("fires_upwind")
    pm = openaq_city_daily_pm25("delhi").rename("pm25")
    M = daily.join([aqd, fires, pm]).reset_index()
    M["fires_upwind"] = M["fires_upwind"].fillna(0)
    M["vent"] = M["blh"] * M["ws"]
    M["dow"] = M["date"].dt.dayofweek
    M["doy_sin"] = np.sin(2 * np.pi * M["date"].dt.dayofyear / 365.25)
    M = M.dropna(subset=["pm25"])
    STATS["merged_table_days"] = int(len(M))
    feats = ["blh", "vent", "ws", "t2m", "rh", "sp", "prec", "cloud",
             "cams_pm25", "cams_aod", "cams_dust", "fires_upwind", "doy_sin", "dow"]
    rs = {f_: pearson(M[f_].to_numpy(dtype=float), M["pm25"].to_numpy(dtype=float)) for f_ in feats}
    rs = dict(sorted(rs.items(), key=lambda kv: abs(kv[1]), reverse=True))
    STATS["feature_corr_vs_pm25"] = {k: round(v, 3) for k, v in rs.items()}
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(list(rs.keys())[::-1], list(rs.values())[::-1],
            color=["#c0392b" if v > 0 else "#2980b9" for v in list(rs.values())[::-1]])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Pearson r vs Delhi daily PM2.5")
    ax.set_title(f"Feature-target correlations (Delhi, {len(M)} days, 2022-2026)")
    save(fig, "fig13_feature_correlations.png")
    M.to_parquet(FIG / "delhi_merged_daily_sample.parquet", index=False)


def open_era5(path: str):
    """CRITICAL QUIRK: the new CDS API delivers ZIP archives that cdsapi saves
    under the requested .nc name. Detect + extract the inner NetCDF(s) first.
    (Discovered during EDA: `file era5_india_*.nc` -> 'Zip archive data'.)"""
    import tempfile
    import zipfile

    import xarray as xr
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        members = [n for n in z.namelist() if n.endswith(".nc")]
        tmp = Path(tempfile.mkdtemp())
        parts = []
        for m in members:
            z.extract(m, tmp)
            parts.append(xr.open_dataset(tmp / m))
        return xr.merge(parts) if len(parts) > 1 else parts[0], members
    return xr.open_dataset(path), []


@section("10. ERA5 + MERRA-2 grids: structure sanity check")
def s10():
    import xarray as xr
    era_files = sorted(glob.glob(str(DATA / "03_meteorology" / "era5" / "*.nc")))
    STATS["era5_files"] = len(era_files)
    pick = era_files[48] if len(era_files) > 48 else era_files[0]
    ds, members = open_era5(pick)
    STATS["era5_is_zip_wrapped"] = bool(members)
    STATS["era5_zip_members"] = members
    STATS["era5_vars"] = list(ds.data_vars)
    STATS["era5_grid"] = {d: int(s) for d, s in ds.sizes.items()}
    blh_var = [v for v in ds.data_vars if "blh" in v.lower()] or list(ds.data_vars)[:1]
    da = ds[blh_var[0]].mean(dim=[d for d in ds.dims if "time" in d.lower() or "valid" in d.lower()])
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(da.values, cmap="viridis", aspect="auto",
                   extent=[68, 97, 6, 37], origin="upper")
    plt.colorbar(im, ax=ax, label=f"{blh_var[0]} (monthly mean)")
    ax.set_title(f"ERA5 national grid — {Path(era_files[48] if len(era_files)>48 else era_files[0]).name}")
    ax.set_xlabel("lon"); ax.set_ylabel("lat")
    save(fig, "fig14_era5_grid_sample.png")
    ds.close()
    m2 = sorted(glob.glob(str(DATA / "03_meteorology" / "merra2" / "*.nc4")))
    STATS["merra2_files"] = len(m2)
    if m2:
        dm = xr.open_dataset(m2[0])
        STATS["merra2_vars_sample"] = list(dm.data_vars)[:12]
        dm.close()


@section("11. GEE exports: static OK / time-series broken check")
def s11():
    g = DATA / "02_satellite" / "gee_exports"
    dem = pd.read_csv(g / "aqi_static_dem.csv")
    nl = pd.read_csv(g / "aqi_static_nightlights.csv")
    val_col = "mean" if "mean" in dem.columns else "value"
    STATS["gee_static_ok"] = {"dem_cities": len(dem), "nightlights_cities": len(nl),
                              "dem_delhi_m": round(float(dem.loc[dem.city_slug == "delhi", val_col].iloc[0]), 1)}
    hcho = pd.read_csv(g / "aqi_hcho_2023-01-01_2026-07-10.csv", nrows=100)
    STATS["gee_timeseries_has_value_col"] = ("value" in hcho.columns) or ("mean" in hcho.columns)
    # nightlights vs pollution quick check
    inv = pd.read_csv(FIG / "openaq_inventory.csv")
    j = nl.rename(columns={val_col: "nl"}).merge(inv, left_on="city_slug", right_on="city")
    STATS["r_nightlights_vs_pm25"] = round(
        pearson(j["nl"].to_numpy(dtype=float), j["pm25_mean"].to_numpy(dtype=float)), 3)


def main() -> None:
    all_fns = {"s1": s1, "s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6,
               "s7": s7, "s8": s8, "s9": s9, "s10": s10, "s11": s11}
    picks = [a for a in sys.argv[1:] if a in all_fns]
    # merge with previous stats when rerunning a subset
    prev = FIG / "eda_stats.txt"
    if picks and prev.exists():
        STATS.update(json.loads(prev.read_text(encoding="utf-8")))
    for name, fn in all_fns.items():
        if picks and name not in picks:
            continue
        fn()
    (FIG / "eda_stats.txt").write_text(json.dumps(STATS, indent=2, default=str), encoding="utf-8")
    print(f"\nAll stats -> {FIG / 'eda_stats.txt'}")
    print(f"Figures   -> {FIG}")


if __name__ == "__main__":
    main()
