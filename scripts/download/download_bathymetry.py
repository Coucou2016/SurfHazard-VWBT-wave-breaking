"""Download GEBCO global bathymetry subset."""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

# GEBCO 2024 grid - use WMS or direct subset via NOAA/NCEI
GEBCO_WCS_TEMPLATE = (
    "https://www.gebco.net/data_and_products/gridded_bathymetry_data/"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/bathymetry"))
    parser.add_argument("--method", choices=["gebco2024", "etopo1"], default="etopo1")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.method == "etopo1":
        # NOAA ETOPO1 global 1 arc-minute (large ~400MB)
        url = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO1/data/ice_surface/grid_registered/netcdf/ETOPO1_Ice_g_gdal.grd.gz"
        dest = args.output_dir / "ETOPO1_Ice_g_gdal.grd.gz"
        if dest.exists():
            print(f"Skip (exists): {dest}")
            return
        print(f"Downloading ETOPO1 (~400 MB)...")
        print(f"URL: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "surfhazard/1.0"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(dest, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        print(f"Saved {dest}")
    else:
        readme = args.output_dir / "GEBCO_download_instructions.txt"
        readme.write_text(
            "GEBCO 2024 grid download:\n"
            "1. Visit https://download.gebco.net/\n"
            "2. Select region around site coordinates\n"
            "3. Save GeoTIFF/NetCDF to this directory\n"
            f"Portal: {GEBCO_WCS_TEMPLATE}\n",
            encoding="utf-8",
        )
        print(f"Wrote instructions: {readme}")


if __name__ == "__main__":
    main()
