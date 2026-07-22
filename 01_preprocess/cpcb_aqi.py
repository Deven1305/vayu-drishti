"""
CPCB AQI computation following the National Air Quality Index (2014) methodology.

Sub-index: I_p = ((I_HI - I_LO) / (BP_HI - BP_LO)) * (C - BP_LO) + I_LO
Composite AQI = MAX(sub-indices) — requires ≥3 sub-indices including ≥1 PM.

Unit test (inline): PM2.5 = 110 µg/m³ -> AQI = 265.86
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# -- breakpoint tables ---------------------------------------------------------
# Format: (BP_LO, BP_HI, I_LO, I_HI)
# Concentrations: PM µg/m³ 24h, NO2/SO2/O3 µg/m³ 24h/8h/8h, CO mg/m³ 8h

_BP: dict[str, list[tuple[float, float, int, int]]] = {
    # Source: CPCB National AQI Technical Document (2014)
    # Boundaries are non-overlapping integers: lower category ends at N, next starts at N+1
    "PM2.5": [   # µg/m³ 24h avg
        (0,    30,   0,  50),
        (31,   60,  51, 100),
        (61,   90, 101, 200),
        (91,  120, 201, 300),
        (121, 250, 301, 400),
        (251, 380, 401, 500),
    ],
    "PM10": [    # µg/m³ 24h avg
        (0,    50,   0,  50),
        (51,  100,  51, 100),
        (101, 250, 101, 200),
        (251, 350, 201, 300),
        (351, 430, 301, 400),
        (431, 600, 401, 500),
    ],
    "NO2": [     # µg/m³ 24h avg
        (0,    40,   0,  50),
        (41,   80,  51, 100),
        (81,  180, 101, 200),
        (181, 280, 201, 300),
        (281, 400, 301, 400),
        (401, 800, 401, 500),
    ],
    "SO2": [     # µg/m³ 24h avg
        (0,    40,   0,  50),
        (41,   80,  51, 100),
        (81,  380, 101, 200),
        (381, 800, 201, 300),
        (801, 1600,301, 400),
        (1601,2100,401, 500),
    ],
    "O3": [      # µg/m³ 8h avg
        (0,    50,   0,  50),
        (51,  100,  51, 100),
        (101, 168, 101, 200),
        (169, 208, 201, 300),
        (209, 748, 301, 400),
        (749, 1000,401, 500),
    ],
    "CO": [      # mg/m³ 8h avg
        (0,    1.0,  0,  50),
        (1.1,  2.0, 51, 100),
        (2.1, 10,  101, 200),
        (10.1, 17,  201, 300),
        (17.1, 34,  301, 400),
        (34.1, 46,  401, 500),
    ],
    "NH3": [     # µg/m³ 24h avg
        (0,    200,  0,  50),
        (201,  400, 51, 100),
        (401,  800,101, 200),
        (801, 1200,201, 300),
        (1201,1800,301, 400),
        (1801,2400,401, 500),
    ],
}

_PM_POLLUTANTS = {"PM2.5", "PM10"}


def sub_index(pollutant: str, concentration: float) -> float | None:
    """
    Compute CPCB sub-index for a single pollutant concentration.

    Returns None if concentration is NaN or no breakpoint matches.
    """
    if np.isnan(concentration) or pollutant not in _BP:
        return None
    if concentration < 0:
        return None
    bands = _BP[pollutant]
    # gap-safe, continuous matching: the CPCB integer breakpoints leave gaps
    # (band ends at 30, next starts at 31), so a fractional value like 30.4
    # matched NO band and fell through to 500. Instead, pick the first band
    # whose UPPER bound is >= C, and clamp C into [bp_lo, bp_hi] before
    # interpolating. Monotonic and gap-free. (PM2.5=110 still -> 265.86.)
    for bp_lo, bp_hi, i_lo, i_hi in bands:
        if concentration <= bp_hi:
            c = max(concentration, bp_lo)
            return (i_hi - i_lo) / (bp_hi - bp_lo) * (c - bp_lo) + i_lo
    # above the highest breakpoint -> cap at 500
    return 500.0


def compute_aqi(row: dict[str, float]) -> float | None:
    """
    Compute composite CPCB AQI from a dict of pollutant concentrations.

    Requires ≥3 valid sub-indices AND ≥1 PM sub-index (PM2.5 or PM10).
    Returns None if validity criteria are not met.
    """
    sub_indices: dict[str, float] = {}
    for p, c in row.items():
        si = sub_index(p, c) if not pd.isna(c) else None
        if si is not None:
            sub_indices[p] = si

    if len(sub_indices) < 3:
        return None
    pm_present = any(p in _PM_POLLUTANTS for p in sub_indices)
    if not pm_present:
        return None
    return max(sub_indices.values())


def compute_aqi_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add AQI and AQI_Bucket columns to a DataFrame that has pollutant columns.

    Missing / NaN concentrations are tolerated (≥3-sub-index rule enforced).
    """
    pollutant_cols = [c for c in _BP if c in df.columns]
    df = df.copy()
    df["AQI_computed"] = df[pollutant_cols].apply(
        lambda r: compute_aqi(r.to_dict()), axis=1
    )
    df["AQI_Bucket_computed"] = df["AQI_computed"].map(_bucket)
    return df


def _bucket(aqi: float | None) -> str:
    if aqi is None or np.isnan(aqi):
        return "Unknown"
    if aqi <= 50:   return "Good"
    if aqi <= 100:  return "Satisfactory"
    if aqi <= 200:  return "Moderate"
    if aqi <= 300:  return "Poor"
    if aqi <= 400:  return "Very Poor"
    return "Severe"


# -- inline unit test ----------------------------------------------------------
def _test_pm25_110() -> None:
    """PM2.5 = 110 µg/m³ must yield AQI = 265.86 (within 0.01)."""
    result = sub_index("PM2.5", 110.0)
    expected = 265.86
    assert result is not None
    assert abs(result - expected) < 0.01, f"Got {result}, expected {expected}"
    print(f"[PASS] sub_index(PM2.5=110) = {result:.2f}  (expected {expected})")


if __name__ == "__main__":
    _test_pm25_110()

