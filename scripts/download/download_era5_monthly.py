"""Download ERA5 wave data in small chunks to stay within CDS limits."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cdsapi

# Geographic sites match Yin et al. 2025 / STATUS.md (NOT Waikiki/Huntington).
SITES = {
    "A": {"name": "Currituck_OuterBanks", "lat": 36.37, "lon": -75.83},
    "B": {"name": "OakIsland_NC", "lat": 33.91, "lon": -78.11},
    "C": {"name": "HoraceCaldwell_TX", "lat": 27.84, "lon": -97.05},
    "D": {"name": "PointReyes_CA", "lat": 38.04, "lon": -122.99},
    "E": {"name": "Huangcuo_Xiamen", "lat": 24.431, "lon": 118.132},
    "F": {"name": "XishaBay_Quanzhou", "lat": 24.88, "lon": 118.65},
}

VARIABLES = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
    "peak_wave_period",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/era5"))
    parser.add_argument("--site", default="E", help="Single site letter")
    parser.add_argument("--year", default="2024")
    parser.add_argument("--month", type=int, default=1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    site = args.site.upper()
    if site not in SITES:
        print(f"Unknown site: {site}")
        return

    info = SITES[site]
    lat, lon = info["lat"], info["lon"]
    delta = 0.5
    area = [lat + delta, lon - delta, lat - delta, lon + delta]

    out_nc = args.output_dir / f"era5_{site}_{info['name']}_{args.year}_{args.month:02d}.nc"
    if out_nc.exists():
        print(f"Already exists: {out_nc}")
        return

    c = cdsapi.Client()
    print(f"Downloading {info['name']} ({site}) {args.year}-{args.month:02d}...")
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": VARIABLES,
            "year": args.year,
            "month": [f"{args.month:02d}"],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(0, 24)],
            "area": area,
            "format": "netcdf",
        },
        str(out_nc),
    )
    print(f"  Saved: {out_nc} ({out_nc.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
