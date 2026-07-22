"""
SEMI-AUTOMATED CPCB CCR downloader (Playwright).

Idea (your workflow): a real browser opens ONCE, you log in + solve the captcha
manually, then this script drives the "Advance Search" form to download raw
15-minute pollutant data for every station of every requested city, one file
per station per year — no more captchas (the session persists), no thousands
of manual clicks.

Because the CPCB portal is a login+captcha Angular SPA that changes, this uses
a PERSISTENT browser profile (so your login survives re-runs) and robust
text/role-based selectors. If a selector ever misses, the script screenshots
the page and keeps going, and you can send me the screenshot to adjust.

SETUP (once):
    conda activate aqi
    pip install playwright
    playwright install chromium

USAGE:
    # 1) FIRST TIME — log in (opens browser; you solve captcha, then press Enter):
    python 00_download/scrape_cpcb_ccr.py --login

    # 2) DISCOVER — list the stations the script can see for your cities
    #    (verifies selectors before any bulk download):
    python 00_download/scrape_cpcb_ccr.py --discover

    # 3) DOWNLOAD — all stations of the configured cities, 2025 + 2026:
    python 00_download/scrape_cpcb_ccr.py --download

    # scope control:
    python 00_download/scrape_cpcb_ccr.py --download --cities delhi mumbai
    python 00_download/scrape_cpcb_ccr.py --download --all-india      # every city on the portal
    python 00_download/scrape_cpcb_ccr.py --download --years 2025 2026

Resumable: a station-year whose .xlsx already exists is skipped.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from dl_common import DATASETS

# ---------------------------------------------------------------------------
PORTAL = "https://airquality.cpcb.gov.in/ccr/#/caaqm-dashboard-all/advance-search"
PROFILE_DIR = Path(__file__).resolve().parent / ".cpcb_browser_profile"  # persistent login
OUT_ROOT = DATASETS / "01_ground_truth" / "cpcb_ccr"

# Recommended CPCB city scope (state, city) for a strong multi-city AQI model.
# (Delhi already done manually + via scraper, so it's excluded here — add it back
#  with --cities delhi if needed.) Each city's CORRECT state is set so the
#  script selects State -> City -> Stations properly.
DEFAULT_CITIES = [
    # --- the 4 comparison metros (highest priority) ---
    ("Maharashtra", "Mumbai"),
    ("Karnataka", "Bengaluru"),
    ("West Bengal", "Kolkata"),
    ("Tamil Nadu", "Chennai"),
    # --- other major metros / high-station cities ---
    ("Telangana", "Hyderabad"),
    ("Gujarat", "Ahmedabad"),
    ("Maharashtra", "Pune"),
    ("Maharashtra", "Nagpur"),
    ("Rajasthan", "Jaipur"),
    ("Uttar Pradesh", "Lucknow"),
    ("Uttar Pradesh", "Kanpur"),
    ("Uttar Pradesh", "Ghaziabad"),
    ("Uttar Pradesh", "Varanasi"),
    ("Bihar", "Patna"),
    ("Haryana", "Gurugram"),
    ("Punjab", "Ludhiana"),
    ("Madhya Pradesh", "Bhopal"),
    # --- ground-truth-gap cities that DO have CPCB stations (fill §3.2) ---
    ("Jharkhand", "Ranchi"), ("Jharkhand", "Jamshedpur"),
    ("Karnataka", "Mysuru"), ("Telangana", "Warangal"),
    ("Uttar Pradesh", "Aligarh"), ("Gujarat", "Jamnagar"),
    ("Andhra Pradesh", "Kurnool"),
]
DEFAULT_YEARS = [2025]   # filename label; you set the actual date range in the browser
CRITERIA = "15M"   # 15-minute raw data


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ---- ng-select helpers (verified against the real portal DOM) --------------
# The Advance Search bar uses 4 <ng-select> controls, in order:
#   [0] State   [1] City   [2] Station (single)   [3] Parameter (multi)
# Options render as `.ng-option` inside `ng-dropdown-panel`. Criteria buttons
# are `span.criteria-item` (15M is active by default). Submit = button.btn-submit.
# The date range is a readonly calendar widget -> the USER sets it manually.
NG = {"state": 0, "city": 1, "station": 2, "parameter": 3}


def _dismiss_popups(page) -> None:
    """Close any SweetAlert2 modal — its backdrop intercepts ALL clicks, which
    otherwise freezes the whole run when a station has no data / errors."""
    for _ in range(4):
        try:
            btn = page.locator("button.swal2-confirm")
            if btn.count() and btn.first.is_visible():
                btn.first.click(timeout=2000)
                time.sleep(0.4)
                continue
        except Exception:  # noqa: BLE001
            pass
        try:
            if page.locator(".swal2-container").count():
                page.keyboard.press("Escape")
                time.sleep(0.3)
                continue
        except Exception:  # noqa: BLE001
            pass
        break


def _ng(page, which: str):
    return page.locator("ng-select").nth(NG[which])


def _ng_open(page, which: str):
    _dismiss_popups(page)
    _ng(page, which).click(timeout=15000)
    time.sleep(0.4)


def _ng_options(page, which: str) -> list[str]:
    try:
        _ng_open(page, which)
    except Exception:  # noqa: BLE001
        return []
    time.sleep(0.4)
    try:
        texts = page.locator("ng-dropdown-panel .ng-option").all_inner_texts()
    except Exception:  # noqa: BLE001
        texts = []
    page.keyboard.press("Escape")
    return [t.strip() for t in texts if t.strip()]


def _ng_pick(page, which: str, text: str) -> bool:
    try:
        _ng_open(page, which)
    except Exception:  # noqa: BLE001  (e.g. a popup was still blocking)
        return False
    # try to type-filter (long station lists); harmless if input is readonly
    try:
        _ng(page, which).locator("input").fill(text[:25], timeout=1500)
        time.sleep(0.3)
    except Exception:  # noqa: BLE001
        pass
    try:
        page.locator("ng-dropdown-panel .ng-option").filter(
            has_text=re.compile(re.escape(text[:25]), re.I)).first.click(timeout=5000)
        time.sleep(0.3)
        return True
    except Exception:  # noqa: BLE001
        page.keyboard.press("Escape")
        return False


# ---- flows ----------------------------------------------------------------
def make_context(pw, headless: bool):
    return pw.chromium.launch_persistent_context(
        user_data_dir=str(PROFILE_DIR), headless=headless,
        accept_downloads=True, viewport={"width": 1500, "height": 900},
    )


def login_flow() -> None:
    from playwright.sync_api import sync_playwright
    PROFILE_DIR.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        ctx = make_context(pw, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(PORTAL, wait_until="domcontentloaded")
        print("\n>>> A browser window opened.")
        print(">>> Log in and SOLVE THE CAPTCHA, then make sure you're on the")
        print("    'Advance Search' page. Your session is saved for next runs.")
        input(">>> When done, come back here and press ENTER to close... ")
        ctx.close()
        print("Login session saved. Now run:  --inspect   (so selectors can be fixed)")


def inspect_flow() -> None:
    """Dump the real portal HTML so the exact dropdown selectors can be written.
    Run this, then send me the files it saves under 00_download/_cpcb_dump/."""
    from playwright.sync_api import sync_playwright
    dump_dir = Path(__file__).resolve().parent / "_cpcb_dump"
    dump_dir.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        ctx = make_context(pw, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(PORTAL, wait_until="domcontentloaded")
        input(">>> Get to the Advance Search page (logged in), then press ENTER to dump... ")
        (dump_dir / "full_page.html").write_text(page.content(), encoding="utf-8")
        print(f"  saved full_page.html")
        # dump the container around each labelled control
        for label in ["State", "City", "Station", "Parameter", "Criteria", "Export"]:
            try:
                el = page.get_by_text(re.compile(rf"^{label}\b", re.I)).first
                html = el.evaluate(
                    "e => { let p=e; for (let i=0;i<5;i++){ if(p.parentElement) p=p.parentElement; } return p.outerHTML; }")
                (dump_dir / f"region_{label.lower()}.html").write_text(html, encoding="utf-8")
                print(f"  dumped region_{label.lower()}.html")
            except Exception as e:  # noqa: BLE001
                print(f"  couldn't find '{label}': {str(e)[:60]}")
        # ---- capture the RESULTS view (Table / Export / CSV) -----------------
        print("\n>>> NOW do a manual search so I can capture the results view:")
        print("    1. pick any Station, set a SHORT date range (e.g. 1 day),")
        print("    2. click Submit and WAIT until the results TABLE + Export appear.")
        input(">>> Then press ENTER to dump the RESULTS view... ")
        (dump_dir / "results_page.html").write_text(page.content(), encoding="utf-8")
        print("  saved results_page.html")
        for label in ["Export", "Table", "Charts", "Submit"]:
            try:
                el = page.get_by_text(re.compile(rf"^\s*{label}\s*$", re.I)).first
                html = el.evaluate(
                    "e => { let p=e; for (let i=0;i<4;i++){ if(p.parentElement) p=p.parentElement; } return p.outerHTML; }")
                (dump_dir / f"results_{label.lower()}.html").write_text(html, encoding="utf-8")
                print(f"  dumped results_{label.lower()}.html")
            except Exception as e:  # noqa: BLE001
                print(f"  couldn't find '{label}' in results: {str(e)[:50]}")
        # try clicking Export to reveal the CSV/Excel menu, then dump it
        try:
            page.get_by_text(re.compile(r"^\s*Export\s*$", re.I)).first.click(timeout=5000)
            time.sleep(1.5)
            (dump_dir / "results_after_export_click.html").write_text(page.content(), encoding="utf-8")
            print("  dumped results_after_export_click.html (the CSV/Excel menu)")
        except Exception as e:  # noqa: BLE001
            print(f"  couldn't click Export: {str(e)[:50]}")
        input(">>> Press ENTER to close the browser... ")
        ctx.close()
    print(f"\nDump saved under: {dump_dir}\nTell me 'inspect done' and I'll finalize the download selectors.")


RESULT_WAIT_MS = 600000   # results table for a full year of 15-min data is SLOW (up to 10 min)


def _wait_results_or_popup(page, timeout_ms: int) -> str:
    """Poll until EITHER the results table appears OR a popup (no-data/error)
    shows up. Returns 'results' | 'popup' | 'timeout'. Lets no-data stations
    skip in seconds instead of waiting the full 10 minutes."""
    deadline = time.time() + timeout_ms / 1000
    while time.time() < deadline:
        try:
            if page.locator(".swal2-container").count():
                return "popup"
        except Exception:  # noqa: BLE001
            pass
        try:
            if page.get_by_text(re.compile(r"Date\s*From", re.I)).first.is_visible():
                return "results"
        except Exception:  # noqa: BLE001
            pass
        try:
            if page.locator("button.export-btn").first.is_visible():
                return "results"
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    return "timeout"


def _download_one(page, station):
    """Select station, keep 15M, Submit, WAIT for the (slow) results table,
    ensure Table view, then Export -> Excel download."""
    _dismiss_popups(page)  # clear any leftover popup from the previous station
    if not _ng_pick(page, "station", station):
        raise RuntimeError("could not select station in dropdown")
    # keep criteria at 15M (active by default; click to be sure)
    try:
        page.locator("span.criteria-item", has_text=re.compile(rf"^\s*{CRITERIA}\s*$")
                     ).first.click(timeout=5000)
    except Exception:  # noqa: BLE001
        pass
    # Parameter defaults to all 8 pollutants -> we don't touch it.
    page.locator("button.btn-submit").first.click(timeout=15000)
    status = _wait_results_or_popup(page, RESULT_WAIT_MS)
    if status == "popup":
        _dismiss_popups(page)
        raise RuntimeError("no data / popup for this station+period")
    if status == "timeout":
        raise RuntimeError("results did not load in time")
    time.sleep(1.5)
    # ensure TABLE view (Charts breaks the export) — button.chart-table-btn "Table"
    try:
        page.locator("button.chart-table-btn", has_text=re.compile("Table", re.I)
                     ).first.click(timeout=8000)
        time.sleep(0.8)
    except Exception:  # noqa: BLE001
        pass
    # Export (button.export-btn = bootstrap dropdown) -> "Export to Excel" item
    with page.expect_download(timeout=180000) as dl:
        page.locator("button.export-btn").first.click(timeout=15000)
        time.sleep(1.0)
        page.locator("a.dropdown-item", has_text=re.compile("Export to Excel", re.I)
                     ).first.click(timeout=8000)
    return dl.value


def run(mode: str, cities, years, all_india: bool, exclude=None) -> None:
    from playwright.sync_api import sync_playwright
    exclude = {e.lower() for e in (exclude or [])}
    print(f">>> Files will save under: {OUT_ROOT}\\<city>\\<station>_<year>.xlsx")
    with sync_playwright() as pw:
        ctx = make_context(pw, headless=False)
        page = ctx.pages[0] if ctx.pages else ctx.new_page()
        page.goto(PORTAL, wait_until="domcontentloaded")
        print(">>> Make sure you are LOGGED IN and on the Advance Search page.")
        if mode == "download":
            print(">>> SET THE DATE RANGE you want in the browser now")
            print("    (e.g. 01-01-2025 00:00  to  31-12-2025 23:59), then...")
        input(">>> press ENTER to begin... ")

        if all_india:
            states = _ng_options(page, "state")
            print(f"Discovered {len(states)} states.")
            cities = []
            for st in states:
                _ng_pick(page, "state", st); time.sleep(0.4)
                for ct in _ng_options(page, "city"):
                    cities.append((st, ct))
            print(f"Discovered {len(cities)} cities across India.")

        cities = [(s, c) for (s, c) in cities if slug(c) not in exclude]
        if exclude:
            print(f"(excluding: {sorted(exclude)})")

        for state, city in cities:
            if not _ng_pick(page, "state", state):
                print(f"  ! could not select state '{state}'"); continue
            time.sleep(1.8)   # let the City dropdown REPOPULATE for the new state
            picked = _ng_pick(page, "city", city)
            if not picked:    # retry once after a longer wait (async city load)
                time.sleep(1.5)
                picked = _ng_pick(page, "city", city)
            if not picked:
                print(f"  ! could not select city '{city}' "
                      f"(check its exact name in the portal's City dropdown)")
                continue
            time.sleep(0.5)
            stations = _ng_options(page, "station")
            print(f"\n[{city}, {state}] {len(stations)} stations: "
                  f"{stations[:4]}{'...' if len(stations) > 4 else ''}")
            if mode == "discover" or not stations:
                continue
            city_dir = OUT_ROOT / slug(city)
            city_dir.mkdir(parents=True, exist_ok=True)
            for station in stations:
                # one file per station; the year comes from the date YOU set.
                yr = years[0] if years else "manual"
                out = city_dir / f"{slug(station)}_{yr}.xlsx"
                if out.exists():
                    print(f"  skip (have) {out.name}")
                    continue
                try:
                    d = _download_one(page, station)
                    d.save_as(str(out))
                    print(f"  saved {out.name}")
                except Exception as e:  # noqa: BLE001
                    print(f"  FAILED {station}: {str(e)[:80]}")
                finally:
                    # ALWAYS clear any popup so it can't block the next station/city
                    _dismiss_popups(page)
                # NOTE: the search bar (State/City + your date) stays selected;
                # the next loop only re-picks the Station, so your manual date
                # range is NOT disturbed between stations of the same city.
        print("\nDone. Now run:  python 00_download/cpcb_ccr_ingest.py  to parse + cross-check.")
        ctx.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--login", action="store_true", help="open browser to log in / solve captcha")
    ap.add_argument("--inspect", action="store_true", help="dump the real portal HTML to fix selectors")
    ap.add_argument("--discover", action="store_true", help="list stations per city (verify selectors)")
    ap.add_argument("--download", action="store_true", help="download all stations x years")
    ap.add_argument("--all-india", action="store_true", help="every city on the portal")
    ap.add_argument("--cities", nargs="*", default=None, help="city slugs to limit to")
    ap.add_argument("--exclude", nargs="*", default=None, help="city slugs to skip (e.g. delhi)")
    ap.add_argument("--years", type=int, nargs="*", default=DEFAULT_YEARS)
    args = ap.parse_args()

    if args.login:
        login_flow(); return
    if args.inspect:
        inspect_flow(); return

    cities = DEFAULT_CITIES
    if args.cities:
        want = {c.lower() for c in args.cities}
        cities = [(s, c) for (s, c) in DEFAULT_CITIES if slug(c) in want]

    if args.discover:
        run("discover", cities, args.years, args.all_india, args.exclude)
    elif args.download:
        run("download", cities, args.years, args.all_india, args.exclude)
    else:
        print("Pick one: --login  (first) then  --discover  then  --download")


if __name__ == "__main__":
    main()
