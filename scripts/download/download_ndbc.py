"""Download NDBC buoy wave data for US sites."""
from __future__ import annotations

import argparse
import csv
import urllib.request
from pathlib import Path

BUOYS = {
    "waikiki": "51201",      # NW Hawaii
    "huntington": "46025",   # Santa Monica Basin
}


def fetch_buoy(station: str, year: str) -> str:
    url = f"https://www.ndbc.noaa.gov/view_text_file.php?filename={station}h{year}.txt.gz&dir=data/historical/stdmet/"
    req = urllib.request.Request(url, headers={"User-Agent": "surfhazard/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read().decode(errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ndbc"))
    parser.add_argument("--year", default="2024")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for site, buoy in BUOYS.items():
        print(f"Fetching NDBC {buoy} ({site})...")
        try:
            text = fetch_buoy(buoy, args.year)
            out = args.output_dir / f"{site}_{buoy}_{args.year}.txt"
            out.write_text(text, encoding="utf-8")
            print(f"  Saved {out} ({len(text)} bytes)")
        except Exception as e:
            print(f"  Failed: {e}")


if __name__ == "__main__":
    main()
