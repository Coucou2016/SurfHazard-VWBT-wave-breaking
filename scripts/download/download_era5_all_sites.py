"""Download ERA5 hourly wave/wind data for all VWBT sites via CDS API."""
from __future__ import annotations

import time
from pathlib import Path

import cdsapi
import yaml

# VWBT sites from config
SITES = {
    "A": {"name": "Bondi", "lat": -33.891, "lon": 151.277},
    "B": {"name": "Manly", "lat": -33.797, "lon": 151.288},
    "C": {"name": "Waikiki", "lat": 21.276, "lon": -157.829},
    "D": {"name": "Huntington", "lat": 33.655, "lon": -118.005},
    "E": {"name": "Huangcuo", "lat": 24.431, "lon": 118.132},
    "F": {"name": "Norderney", "lat": 53.707, "lon": 7.152},
}

VARIABLES = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
    "peak_wave_period",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]


def download_site(site: str, info: dict, output_dir: Path, year: str = "2024") -> bool:
    """Download ERA5 data for one site for a full year."""
    lat, lon = info["lat"], info["lon"]
    out_nc = output_dir / f"era5_wave_{site}_{info['name']}_{year}.nc"
    if out_nc.exists():
        print(f"  Site {site} ({info['name']}): already exists, skipping")
        return True

    # Bounding box: [North, West, South, East]
    delta = 1.0  # ~1 degree around site
    area = [lat + delta, lon - delta, lat - delta, lon + delta]

    print(f"  Site {site} ({info['name']}): downloading {year}...")
    c = cdsapi.Client()
    try:
        c.retrieve(
            "reanalysis-era5-single-levels",
            {
                "product_type": "reanalysis",
                "variable": VARIABLES,
                "year": year,
                "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in range(0, 24)],
                "area": area,
                "format": "netcdf",
            },
            str(out_nc),
        )
        print(f"    Saved: {out_nc}")
        return True
    except Exception as e:
        print(f"    Error: {e}")
        return False


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/era5"))
    parser.add_argument("--sites", nargs="*", default=None, help="Site letters, e.g. A B C")
    parser.add_argument("--year", default="2024")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sites_to_process = args.sites if args.sites else list(SITES.keys())

    print(f"Downloading ERA5 for sites: {sites_to_process} (year={args.year})")
    for site in sites_to_process:
        if site not in SITES:
            print(f"Unknown site: {site}")
            continue
        download_site(site, SITES[site], args.output_dir, args.year)
        time.sleep(2)  # Rate limit courtesy

    print("Done.")


if __name__ == "__main__":
    main()
