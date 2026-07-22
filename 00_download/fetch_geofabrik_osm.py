"""
ZERO-CREDENTIAL. OpenStreetMap India extract from Geofabrik (a plain file
download — works everywhere, unlike the Overpass API which is blocked in some
sandboxes). This one .pbf contains every road, industrial/construction
polygon, school, hospital, brick kiln, etc. for the whole country.

Extract features locally afterwards with pyrosm (pip install pyrosm):
    from pyrosm import OSM
    osm = OSM("india-latest.osm.pbf", bounding_box=[76.84,28.40,77.35,28.88])
    roads      = osm.get_network(network_type="driving")
    landuse    = osm.get_landuse()          # industrial / construction
    pois       = osm.get_pois({"amenity": ["school","hospital"]})

~1.7 GB download. Resumable via HTTP range (curl -C -) if interrupted.

Usage:  python fetch_geofabrik_osm.py
"""

from __future__ import annotations

import subprocess

from dl_common import DATASETS

OUT_DIR = DATASETS / "04_landuse_activity" / "osm"
URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "india-latest.osm.pbf"
    print(f"Downloading India OSM extract (~1.7 GB) -> {out}")
    # curl with resume (-C -) so an interrupted download continues, not restarts
    subprocess.run(
        ["curl", "-L", "-C", "-", "--fail", "--retry", "3", "-o", str(out), URL],
        check=False,
    )
    if out.exists():
        print(f"Done. {out.name} = {out.stat().st_size/1e9:.2f} GB")
    else:
        print("Download did not complete; re-run to resume.")


if __name__ == "__main__":
    main()
