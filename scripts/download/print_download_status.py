"""Print download status summary for all data sources."""
from __future__ import annotations

import json
from pathlib import Path


SITE_ZIPS = [f"Set_A_site_{s}.zip" for s in "ABCDEF"] + [f"Set_B_site_{s}.zip" for s in "ABCDEF"]


def dir_size_and_count(path: Path, deep: bool = True) -> tuple[float, int]:
    """Return (MB, file_count). deep=False counts top-level only (fast)."""
    if not path.exists():
        return 0.0, 0
    if not deep:
        entries = list(path.iterdir())
        n_files = sum(1 for p in entries if p.is_file())
        n_dirs = sum(1 for p in entries if p.is_dir())
        size = sum(p.stat().st_size for p in entries if p.is_file())
        return size / 1e6, n_files + n_dirs
    total = 0
    n = 0
    for f in path.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
                n += 1
        except OSError:
            continue
    return total / 1e6, n


def main() -> None:
    root = Path(".")
    # Skip deep scan on VWBT extracted (500k+ files) and large Rip* trees.
    checks = [
        ("VWBT raw zips", root / "data/vwbt/raw", True),
        ("VWBT extracted (top)", root / "data/vwbt/extracted", False),
        ("VWBT flat junctions", root / "data/processed/WB_Set_B_jpg", False),
        ("ERA5 CSV", root / "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv", True),
        ("RipVIS (top)", root / "data/ripvis", False),
        ("RipAID (top)", root / "data/ripaid", False),
        ("WebCOOS", root / "data/webcoos", True),
        ("NOAA tides", root / "data/tides", True),
        ("NDBC", root / "data/ndbc", True),
        ("Bathymetry", root / "data/bathymetry", True),
        ("BHI locked CSV", root / "outputs/bhi/bhi_features.csv", True),
        ("BHI dtype-rev CSV", root / "outputs/bhi/bhi_features_dtype_rev.csv", True),
    ]
    print("=== SurfHazard Download Status ===")
    for name, path, deep in checks:
        if path.is_file():
            print(f"{name}: {path.stat().st_size / 1e6:.1f} MB ({path})")
        elif path.is_dir():
            if name == "VWBT flat junctions":
                n_dirs = sum(1 for p in path.iterdir() if p.is_dir())
                print(f"{name}: {n_dirs} clip dirs ({path})")
            else:
                mb, n = dir_size_and_count(path, deep=deep)
                print(f"{name}: {mb:.1f} MB, {n} entries ({path})")
        else:
            print(f"{name}: NOT FOUND")

    raw = root / "data/vwbt/raw"
    have = [n for n in SITE_ZIPS if (raw / n).exists() and (raw / n).stat().st_size > 1_000_000]
    print(f"\nVWBT per-site zips: {len(have)}/{len(SITE_ZIPS)} (authoritative completeness)")
    for n in SITE_ZIPS:
        p = raw / n
        mark = "OK" if p.exists() else "MISS"
        mb = f"{p.stat().st_size/1e6:.1f}MB" if p.exists() else "-"
        print(f"  [{mark}] {n} {mb}")

    sampled = root / "data/ripvis/train/sampled_images.zip"
    sampled_out = root / "data/ripvis/train/sampled_images"
    if sampled.exists():
        n_ex = 0
        if sampled_out.exists():
            n_ex = sum(1 for _ in sampled_out.rglob("*") if _.is_file())
        print(f"\nRipVIS sampled_images.zip: {sampled.stat().st_size/1e9:.2f} GB; extracted files={n_ex}")

    ripaid_zip = root / "data/ripaid/RipAID_v1.0.0.zip"
    if ripaid_zip.exists():
        print(f"RipAID zip: {ripaid_zip.stat().st_size/1e9:.2f} GB")

    etopo = root / "data/bathymetry/ETOPO1_Ice_g_gdal.grd.gz"
    print(f"ETOPO1: {'present' if etopo.exists() else 'MISSING'}")

    status = root / "data/vwbt/figshare_download_status.json"
    if status.exists():
        data = json.loads(status.read_text(encoding="utf-8"))
        done = sum(1 for d in data if d.get("downloaded"))
        print(f"\nfigshare_download_status.json: {done}/{len(data)} marked downloaded")

    core = [
        ("VWBT Set_A+B site zips", len(have) == 12),
        ("ERA5 by-clip CSV", (root / "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv").exists()),
        ("Flat 9000 junctions", (root / "data/processed/WB_Set_B_jpg").exists() and sum(1 for _ in (root / "data/processed/WB_Set_B_jpg").iterdir()) >= 9000),
        ("RipVIS index", (root / "data/ripvis/ripvis_index.csv").exists()),
        ("RipAID zip", ripaid_zip.exists()),
        ("ETOPO1", etopo.exists()),
        ("BHI locked", (root / "outputs/bhi/bhi_features.csv").exists()),
    ]
    ok = sum(1 for _, v in core if v)
    print(f"\nCore completeness: {ok}/{len(core)} ({100 * ok / len(core):.0f}%)")
    for name, v in core:
        print(f"  [{'x' if v else ' '}] {name}")


if __name__ == "__main__":
    main()
