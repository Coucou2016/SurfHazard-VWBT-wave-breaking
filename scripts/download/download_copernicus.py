"""Download Copernicus Marine wave products (requires credentials)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/copernicus"))
    parser.add_argument("--lat", type=float, default=24.43)
    parser.add_argument("--lon", type=float, default=118.13)
    args = parser.parse_args()

    user = os.environ.get("COPERNICUSMARINE_USERNAME")
    pwd = os.environ.get("COPERNICUSMARINE_PASSWORD")
    if not user or not pwd:
        print("Set COPERNICUSMARINE_USERNAME and COPERNICUSMARINE_PASSWORD")
        print("Register: https://marine.copernicus.eu/")
        readme = args.output_dir / "README_credentials.txt"
        args.output_dir.mkdir(parents=True, exist_ok=True)
        readme.write_text(
            "Copernicus Marine download requires account.\n"
            "pip install copernicusmarine\n"
            "copernicusmarine login\n",
            encoding="utf-8",
        )
        return

    try:
        import copernicusmarine
    except ImportError:
        print("Install: pip install copernicusmarine")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "wave_subset.nc"
    copernicusmarine.subset(
        dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        variables=["VHM0", "VTPK", "VMDR"],
        minimum_longitude=args.lon - 0.5,
        maximum_longitude=args.lon + 0.5,
        minimum_latitude=args.lat - 0.5,
        maximum_latitude=args.lat + 0.5,
        start_datetime="2024-01-01T00:00:00",
        end_datetime="2024-12-31T23:59:59",
        output_filename=str(out),
    )
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
