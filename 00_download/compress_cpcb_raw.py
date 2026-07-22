"""
Archive the raw CPCB CCR downloads (.xlsx) to save space / reduce clutter.

The MODEL trains on the *_clean.parquet files (produced by cpcb_ccr_ingest.py),
not the raw .xlsx — so once every station is parsed, the raw files are just a
backup. This bundles each city's raw .xlsx into one zip, and (optionally) deletes
the loose files afterwards. It refuses to delete an xlsx that has no matching
parquet yet (so you never lose un-parsed data).

Note: .xlsx is already a zipped format, so the archive is mostly for tidiness +
a modest saving; the big win is `--delete` (reclaim the raw space, keep parquet).

Usage:
    python 00_download/compress_cpcb_raw.py                 # zip all cities (keep originals)
    python 00_download/compress_cpcb_raw.py --city delhi    # one city
    python 00_download/compress_cpcb_raw.py --delete        # zip THEN delete loose xlsx
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

from dl_common import DATASETS

CCR = DATASETS / "01_ground_truth" / "cpcb_ccr"


def _mb(paths) -> float:
    return sum(p.stat().st_size for p in paths) / 1e6


def parsed_stations(city_dir: Path) -> set[str]:
    """station-year slugs that already have a clean parquet."""
    return {p.name.replace("_clean.parquet", "") for p in city_dir.glob("*_clean.parquet")}


def process_city(city_dir: Path, delete: bool) -> None:
    xlsx = sorted(city_dir.glob("*.xlsx"))
    if not xlsx:
        return
    parsed = parsed_stations(city_dir)  # e.g. {"alipur_delhi_dpcc_2025", ...}
    zip_path = city_dir / f"_raw_xlsx_{city_dir.name}.zip"
    before = _mb(xlsx)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in xlsx:
            z.write(f, arcname=f.name)
    zsize = zip_path.stat().st_size / 1e6
    print(f"[{city_dir.name}] {len(xlsx)} xlsx = {before:.1f} MB -> zip {zsize:.1f} MB "
          f"({100*(1-zsize/before):.0f}% smaller)  -> {zip_path.name}")

    if delete:
        # only delete an xlsx whose station-year has a parquet (data is safe)
        deleted = kept = 0
        for f in xlsx:
            base = re.sub(r"\.xlsx$", "", f.name)
            # RealTimeReport_* manual files: keep unless their parsed parquet exists;
            # we can't map their name -> station, so keep them (they're already zipped).
            year_match = re.search(r"_(20\d\d)$", base)
            safe = any(base == p for p in parsed) if year_match else False
            if safe:
                f.unlink(); deleted += 1
            else:
                kept += 1
        print(f"  deleted {deleted} parsed xlsx, kept {kept} (unmapped/unparsed). "
              f"Raw now archived in {zip_path.name}; parquets untouched.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=None, help="single city slug (default: all)")
    ap.add_argument("--delete", action="store_true", help="delete loose xlsx after zipping (parsed ones only)")
    args = ap.parse_args()

    dirs = [CCR / args.city] if args.city else [d for d in CCR.iterdir() if d.is_dir()]
    total_parq = sum(_mb(list(d.glob("*_clean.parquet"))) for d in dirs if d.exists())
    for d in dirs:
        if d.exists():
            process_city(d, args.delete)
    print(f"\nTraining data (kept): {total_parq:.1f} MB of *_clean.parquet across "
          f"{len([d for d in dirs if d.exists()])} cities.")


if __name__ == "__main__":
    main()
