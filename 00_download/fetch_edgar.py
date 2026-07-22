"""
ZERO-CREDENTIAL. EDGAR v6.1 gridded emission inventory (0.1deg) — the
sector-resolved emissions our SHAP source-attribution is validated against
(the "attribution vs ground-truth inventory" judging line).

Downloads, for the latest available year, the key pollutant x sector .zip
grids and keeps them for cropping to India later.

Substances: PM2.5, NOx, SO2, CO, NMVOC  (map to our attribution buckets)
Sectors:    ENE (power), IND (industry), TRO (road transport), RCO
            (residential), AWB (ag-waste burning), AGS (agriculture),
            REF_TRF (refineries), TOTALS
Verified URL pattern (checked live):
  {BASE}/{SUB}/{SECTOR}/EDGARv6.1_{SUB}_{YEAR}_{SECTOR}.0.1x0.1.zip

Usage:  python fetch_edgar.py
"""

from __future__ import annotations

import requests

from dl_common import DATASETS

OUT_DIR = DATASETS / "05_attribution_groundtruth" / "edgar"
BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EDGAR/datasets/v61_AP"

SUBSTANCES = ["PM2.5", "NOx", "SO2", "CO", "NMVOC"]
# sector codes vary slightly by substance; the downloader skips any that 404,
# so we list every code we care about and keep whatever exists.
SECTORS = [
    "TOTALS", "ENE", "IND", "RCO", "AWB", "AGS", "REF_TRF",
    "TRO", "TRO_RES", "TRO_noRES", "TNR_Other", "PRO", "SWD_INC",
]
YEAR = 2018  # v6.1 latest available year


def try_download(sub: str, sector: str) -> bool:
    fname = f"EDGARv6.1_{sub}_{YEAR}_{sector}.0.1x0.1.zip"
    url = f"{BASE}/{sub}/{sector}/{fname}"
    out = OUT_DIR / sub / fname
    if out.exists():
        return True
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        r = requests.get(url, timeout=120)
        if r.status_code == 200 and len(r.content) > 500:
            out.write_bytes(r.content)
            print(f"  {sub}/{sector} -> {len(r.content)/1e3:.0f} KB")
            return True
        print(f"  {sub}/{sector} -> HTTP {r.status_code} (sector may not exist for this substance)")
    except requests.RequestException as e:
        print(f"  {sub}/{sector} -> FAILED {e}")
    return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"EDGAR v6.1 AP, year {YEAR}, 0.1deg gridded emissions:\n")
    ok = 0
    for sub in SUBSTANCES:
        for sector in SECTORS:
            if try_download(sub, sector):
                ok += 1
    print(f"\nDone. {ok} grids under 05_attribution_groundtruth/edgar/")
    print("Note: each .zip contains a global 0.1deg NetCDF; crop to India bbox when featurising.")


if __name__ == "__main__":
    main()
