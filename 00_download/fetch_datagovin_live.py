"""
CREDENTIAL-GATED (DATA_GOV_IN_API_KEY). Live CPCB real-time AQI snapshot for
the whole country from the data.gov.in open API — powers the dashboard's live
ticker (current hourly values at every CAAQMS station nationwide).

This is a SNAPSHOT (current hour), not history. History = OpenAQ (fetch_openaq)
or manual CPCB CCR.

Setup:  put DATA_GOV_IN_API_KEY in .env
        (https://www.data.gov.in -> "Real time Air Quality Index" -> Get API Key)
Usage:  python fetch_datagovin_live.py
"""

from __future__ import annotations

import pandas as pd
import requests

from dl_common import DATASETS, load_env, require

OUT_DIR = DATASETS / "01_ground_truth" / "data_gov_in_live"
# resource id for the CPCB real-time AQI dataset on data.gov.in
RESOURCE_ID = "3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
URL = f"https://api.data.gov.in/resource/{RESOURCE_ID}"


def main() -> None:
    env = load_env()
    key = require(env, "DATA_GOV_IN_API_KEY")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, offset, limit = [], 0, 500
    while True:
        for attempt in range(3):
            try:
                r = requests.get(URL, params={
                    "api-key": key, "format": "json", "limit": limit, "offset": offset,
                }, timeout=180)
                r.raise_for_status()
                break
            except requests.exceptions.RequestException:
                if attempt == 2:
                    raise
                continue
        recs = r.json().get("records", [])
        rows += recs
        if len(recs) < limit:
            break
        offset += limit

    if not rows:
        print("No records returned — check the API key and resource id.")
        return
    df = pd.DataFrame(rows)
    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%dT%H%M")
    out = OUT_DIR / f"cpcb_live_aqi_{stamp}.csv"
    df.to_csv(out, index=False)
    print(f"{len(df):,} station-pollutant rows -> {out.name}")
    if "state" in df.columns:
        print(f"states: {df['state'].nunique()}, cities: {df.get('city', pd.Series()).nunique()}")


if __name__ == "__main__":
    main()
