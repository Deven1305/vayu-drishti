"""
Expands the hand-built sparse key-dates calendar into a full daily flag
table (every day 2023-01-01 -> 2026-12-31) ready to left-join onto the
hourly training table on the `date` column.

Season windows (per 02_DATASETS_30DAY_DOWNLOAD_PLAN.md SS6 rows 9-11):
    paddy stubble : Oct 15 -> Nov 30 each year
    wheat stubble : Apr 01 -> May 31 each year
    forest fire   : Mar 01 -> May 31 each year
Diwali +/-7 day window flagged for the event-study validation (row 9).

Usage:
    python build_calendar_features.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "datasets" / "06_calendar"
SPARSE_PATH = ROOT / "india_aqi_calendar_2023_2026.csv"
OUT_PATH = ROOT / "daily_calendar_features_2020_2026.csv"

DIWALI_DATES = {
    2020: "2020-11-14",
    2021: "2021-11-04",
    2022: "2022-10-24",
    2023: "2023-11-12",
    2024: "2024-11-01",
    2025: "2025-10-21",  # verify against official govt calendar before final use
    2026: "2026-11-08",  # verify against official govt calendar before final use
}

# COVID-19 lockdown phases (a natural experiment: traffic/industry collapsed
# while met stayed normal -> gold for source attribution). Flag them so the
# model can learn / exclude them and the deck can show the "clean air" period.
COVID_PHASES = [
    ("2020-03-25", "2020-05-31", "national_lockdown_1_4"),
    ("2020-06-01", "2020-09-30", "phased_unlock"),
    ("2021-04-15", "2021-06-15", "delta_wave_partial_lockdowns"),
]


def build() -> pd.DataFrame:
    sparse = pd.read_csv(SPARSE_PATH, parse_dates=["date"])

    full_range = pd.date_range("2020-01-01", "2026-12-31", freq="D")
    df = pd.DataFrame({"date": full_range})
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.dayofweek.isin([5, 6]).astype(int)

    # merge sparse holiday/event flags
    holiday_cols = ["date", "is_national_holiday", "holiday_name"]
    df = df.merge(sparse[holiday_cols], on="date", how="left")
    df["is_national_holiday"] = df["is_national_holiday"].fillna(0).astype(int)

    # season windows, computed per year (not relying on sparse rows for every day)
    df["is_paddy_stubble_season"] = 0
    df["is_wheat_stubble_season"] = 0
    df["is_forest_fire_season"] = 0
    for yr in df["year"].unique():
        df.loc[df["date"].between(f"{yr}-10-15", f"{yr}-11-30"), "is_paddy_stubble_season"] = 1
        df.loc[df["date"].between(f"{yr}-04-01", f"{yr}-05-31"), "is_wheat_stubble_season"] = 1
        df.loc[df["date"].between(f"{yr}-03-01", f"{yr}-05-31"), "is_forest_fire_season"] = 1

    # Diwali +/- 7 day window with signed day-offset (for the event-study, row 9)
    df["diwali_day_offset"] = pd.NA
    for yr, dstr in DIWALI_DATES.items():
        d0 = pd.Timestamp(dstr)
        for offset in range(-7, 8):
            df.loc[df["date"] == d0 + pd.Timedelta(days=offset), "diwali_day_offset"] = offset
    df["is_diwali_window"] = df["diwali_day_offset"].notna().astype(int)

    # COVID lockdown phase flags (natural experiment for source attribution)
    df["is_covid_lockdown"] = 0
    df["covid_phase"] = ""
    for a, b, label in COVID_PHASES:
        mask = df["date"].between(a, b)
        df.loc[mask, "is_covid_lockdown"] = 1
        df.loc[mask, "covid_phase"] = label

    # calendar encodings used directly as ML features
    import numpy as np
    df["doy_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofyear / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofweek / 7)

    return df


def main() -> None:
    df = build()
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df):,} daily rows -> {OUT_PATH}")
    print(df[df["is_diwali_window"] == 1][["date", "diwali_day_offset"]].to_string(index=False))


if __name__ == "__main__":
    main()
