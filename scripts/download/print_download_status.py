"""Print download status summary for all data sources."""
from __future__ import annotations

import json
from pathlib import Path


def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main() -> None:
    root = Path(".")
    checks = [
        ("VWBT raw zips", root / "data/vwbt/raw"),
        ("VWBT processed clips", root / "data/processed/WB_Set_B_jpg"),
        ("ERA5 CSV", root / "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv"),
        ("RipVIS", root / "data/ripvis"),
        ("RipAID", root / "data/ripaid"),
        ("WebCOOS", root / "data/webcoos"),
        ("NOAA tides", root / "data/tides"),
        ("NDBC", root / "data/ndbc"),
        ("BHI output", root / "outputs/bhi/bhi_features.csv"),
    ]
    print("=== SurfHazard Download Status ===")
    for name, path in checks:
        if path.is_file():
            mb = path.stat().st_size / 1e6
            print(f"{name}: {mb:.1f} MB ({path})")
        elif path.is_dir():
            mb = dir_size(path) / 1e6
            n_files = sum(1 for _ in path.rglob("*") if _.is_file())
            print(f"{name}: {mb:.1f} MB, {n_files} files ({path})")
        else:
            print(f"{name}: NOT FOUND")

    status = root / "data/vwbt/figshare_download_status.json"
    if status.exists():
        data = json.loads(status.read_text())
        done = sum(1 for d in data if d.get("downloaded"))
        print(f"\nFigshare files complete: {done}/{len(data)}")


if __name__ == "__main__":
    main()
