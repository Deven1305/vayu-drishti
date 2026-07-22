"""
ZERO-CREDENTIAL. NOAA GFS 0.25deg forecast for the WHOLE India bbox in one
shot (one national subset per lead hour covers every city -> far cheaper than
per-city pulls). Auto-detects the latest available cycle.

Variables: HPBL (boundary layer height), TMP/DPT 2m, UGRD/VGRD 10m,
PRES surface, APCP precip. Lead hours f024/f048/f072 (24/48/72h forecast).

Read the GRIB2 with:  xarray.open_dataset(path, engine="cfgrib")
(needs:  pip install cfgrib eccodes)

Usage:  python fetch_gfs_forecast.py
"""

from __future__ import annotations

import datetime as dt

import requests

from dl_common import DATASETS, INDIA_BBOX

OUT_DIR = DATASETS / "03_meteorology" / "gfs_forecast"
LEADS = ["f024", "f048", "f072"]
VARS = ["HPBL", "TMP", "DPT", "UGRD", "VGRD", "PRES", "APCP"]


def build_url(date: str, cyc: str, lead: str) -> str:
    b = INDIA_BBOX
    var_flags = "".join(f"&var_{v}=on" for v in VARS)
    return (
        "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
        f"?dir=%2Fgfs.{date}%2F{cyc}%2Fatmos"
        f"&file=gfs.t{cyc}z.pgrb2.0p25.{lead}"
        f"{var_flags}&lev_surface=on&lev_10_m_above_ground=on&lev_2_m_above_ground=on"
        f"&subregion=&toplat={b['north']}&leftlon={b['west']}"
        f"&rightlon={b['east']}&bottomlat={b['south']}"
    )


def find_latest_cycle() -> tuple[str, str]:
    """Try today's then yesterday's cycles (18->00) until one returns data."""
    now = dt.datetime.now(dt.timezone.utc)
    for day_offset in (0, 1):
        d = (now - dt.timedelta(days=day_offset)).strftime("%Y%m%d")
        for cyc in ("18", "12", "06", "00"):
            url = build_url(d, cyc, "f024")
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200 and len(r.content) > 1000:
                    return d, cyc
            except requests.RequestException:
                continue
    raise RuntimeError("no available GFS cycle found in the last 2 days")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    date, cyc = find_latest_cycle()
    print(f"Latest GFS cycle: {date} {cyc}z\n")
    for lead in LEADS:
        url = build_url(date, cyc, lead)
        r = requests.get(url, timeout=60)
        out = OUT_DIR / f"gfs_{date}{cyc}z_india_{lead}.grib2"
        out.write_bytes(r.content)
        print(f"  {lead} -> {out.name}  ({len(r.content):,} bytes)")
    print(f"\nDone. National India GFS forecast under {OUT_DIR}")


if __name__ == "__main__":
    main()
