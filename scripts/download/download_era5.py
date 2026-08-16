"""Download ERA5 offshore wave/wind via CDS API (requires ~/.cdsapirc)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/era5"))
    parser.add_argument("--lat", type=float, default=24.43)
    parser.add_argument("--lon", type=float, default=118.13)
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2024-12-31")
    args = parser.parse_args()

    cdsapirc = Path.home() / ".cdsapirc"
    if not cdsapirc.exists():
        print("ERROR: ~/.cdsapirc not found.")
        print("Register at https://cds.climate.copernicus.eu/ and create ~/.cdsapirc:")
        print("  url: https://cds.climate.copernicus.eu/api")
        print("  key: <UID>:<API_KEY>")
        print("See accounts/credentials.template.md for details.")
        return

    try:
        import cdsapi
    except ImportError:
        print("Install: pip install cdsapi")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    out_nc = args.output / f"era5_wave_{args.lat}_{args.lon}.nc"
    c = cdsapi.Client()
    c.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": [
                "significant_height_of_combined_wind_waves_and_swell",
                "mean_wave_period",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
            ],
            "year": args.start[:4],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(0, 24)],
            "area": [args.lat + 0.5, args.lon - 0.5, args.lat - 0.5, args.lon + 0.5],
            "format": "netcdf",
        },
        str(out_nc),
    )
    print(f"Saved {out_nc}")


if __name__ == "__main__":
    main()
