"""
CREDENTIAL-GATED (NASA Earthdata login). MERRA-2 speciated aerosol reanalysis
(M2T1NXAER) — the dust-vs-black-carbon-vs-sulfate discriminator + a
reanalysis-PM2.5 comparison layer. Optional / lower priority (the dust
discriminator can also come from Open-Meteo's `dust` field already on disk).

Uses the `earthaccess` library which reads ~/.netrc for Earthdata auth.

Setup (see doc 05 s5.7):
  1. https://urs.earthdata.nasa.gov -> register
  2. authorize application "NASA GESDISC DATA ARCHIVE"
  3. create  C:/Users/<you>/.netrc  with:
       machine urs.earthdata.nasa.gov login <user> password <pass>
  4. pip install earthaccess
Usage:  python fetch_merra2.py --start 2023-10-01 --end 2023-12-15
"""

from __future__ import annotations

import argparse
import os

from dl_common import DATASETS, INDIA_BBOX_WSEN, load_env

OUT_DIR = DATASETS / "03_meteorology" / "merra2"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-10-01")
    ap.add_argument("--end", default="2023-12-15")
    ap.add_argument("--collection", default="M2T1NXAER",
                    help="M2T1NXAER=aerosol, M2T1NXSLV=single-level met")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import earthaccess  # imported here so file is readable without the lib
    except ImportError:
        raise SystemExit("[SETUP] pip install earthaccess  (Earthdata creds via .env or ~/.netrc — doc 05 s5.7)")
    # prefer .env credentials (EARTHDATA_USERNAME/PASSWORD); fall back to .netrc
    env = load_env()
    if env.get("EARTHDATA_USERNAME") and env.get("EARTHDATA_PASSWORD"):
        os.environ["EARTHDATA_USERNAME"] = env["EARTHDATA_USERNAME"]
        os.environ["EARTHDATA_PASSWORD"] = env["EARTHDATA_PASSWORD"]
        auth = earthaccess.login(strategy="environment")
    else:
        auth = earthaccess.login()  # tries ~/.netrc / interactive
    if not getattr(auth, "authenticated", False):
        raise SystemExit("[SETUP] Earthdata auth failed — check EARTHDATA_USERNAME/PASSWORD in .env")
    w, s, e, n = INDIA_BBOX_WSEN
    print(f"Searching {args.collection} {args.start}..{args.end} over India ...")
    results = earthaccess.search_data(
        short_name=args.collection,
        temporal=(args.start, args.end),
        bounding_box=(w, s, e, n),
    )
    print(f"  {len(results)} granules found; downloading ...")
    earthaccess.download(results, str(OUT_DIR))
    print(f"\nDone. MERRA-2 files under {OUT_DIR}")


if __name__ == "__main__":
    main()
