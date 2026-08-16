"""Build or refresh vwbt_master_metadata.csv from local clips, camera geography, and Set_A mp4s.

Does not walk JPG frames. Set_A presence is determined from *.mp4 stems under
data/vwbt/extracted/Set_A_site_* only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import yaml

# Fallback if configs/project.yaml cameras: is missing (Yin et al. 2025 Table 2).
CAMERA_GEO = {
    "currituck_hampton_inn": {
        "site": "A", "site_name": "Currituck Hampton Inn, Corolla, NC",
        "country": "USA", "lat": 36.378, "lon": -75.826,
    },
    "jennette_north": {
        "site": "A", "site_name": "Jennette's Pier (north), Nags Head, NC",
        "country": "USA", "lat": 35.912, "lon": -75.597,
    },
    "jennette_south": {
        "site": "A", "site_name": "Jennette's Pier (south), Nags Head, NC",
        "country": "USA", "lat": 35.912, "lon": -75.597,
    },
    "oakisland_east": {
        "site": "B", "site_name": "Oak Island east, NC",
        "country": "USA", "lat": 33.913, "lon": -78.224,
    },
    "oakisland_west": {
        "site": "B", "site_name": "Oak Island west, NC",
        "country": "USA", "lat": 33.913, "lon": -78.224,
    },
    "horace_caldwell": {
        "site": "C", "site_name": "Horace Caldwell Pier, Port Aransas, TX",
        "country": "USA", "lat": 27.828, "lon": -97.053,
    },
    "tmmc_prls": {
        "site": "D", "site_name": "Point Reyes National Seashore, CA (tmmc_prls)",
        "country": "USA", "lat": 37.994, "lon": -122.974,
    },
    "huangcuo_c1": {
        "site": "E", "site_name": "Huangcuo, Xiamen (c1)",
        "country": "China", "lat": 24.454, "lon": 118.168,
    },
    "huangcuo_c2": {
        "site": "E", "site_name": "Huangcuo, Xiamen (c2)",
        "country": "China", "lat": 24.454, "lon": 118.168,
    },
    "huangcuo_c3": {
        "site": "E", "site_name": "Huangcuo, Xiamen (c3)",
        "country": "China", "lat": 24.454, "lon": 118.168,
    },
    "huangcuo_c4": {
        "site": "E", "site_name": "Huangcuo, Xiamen (c4)",
        "country": "China", "lat": 24.454, "lon": 118.168,
    },
    "xishawan_c1": {
        "site": "F", "site_name": "Xisha Bay, Quanzhou (c1)",
        "country": "China", "lat": 24.883, "lon": 118.920,
    },
    "xishawan_c2": {
        "site": "F", "site_name": "Xisha Bay, Quanzhou (c2)",
        "country": "China", "lat": 24.883, "lon": 118.920,
    },
    "xishawan_c3": {
        "site": "F", "site_name": "Xisha Bay, Quanzhou (c3)",
        "country": "China", "lat": 24.883, "lon": 118.920,
    },
    "xishawan_c4": {
        "site": "F", "site_name": "Xisha Bay, Quanzhou (c4)",
        "country": "China", "lat": 24.883, "lon": 118.920,
    },
}

CAMERA_PREFIX = [
    "currituck_hampton_inn", "jennette_north", "jennette_south",
    "oakisland_east", "oakisland_west", "horace_caldwell", "tmmc_prls",
    "huangcuo_c1", "huangcuo_c2", "huangcuo_c3", "huangcuo_c4",
    "xishawan_c1", "xishawan_c2", "xishawan_c3", "xishawan_c4",
]


def load_camera_geo(project_yaml: Path) -> dict:
    geo = dict(CAMERA_GEO)
    if not project_yaml.exists():
        return geo
    cfg = yaml.safe_load(project_yaml.read_text(encoding="utf-8")) or {}
    for cam, info in (cfg.get("cameras") or {}).items():
        geo[cam] = {
            "site": info.get("site", "?"),
            "site_name": info.get("site_name", ""),
            "country": info.get("country", ""),
            "lat": info.get("lat", ""),
            "lon": info.get("lon", ""),
        }
    return geo


def camera_from_clip_id(clip_id: str) -> str:
    m = re.match(r"^(Plunging|Spilling|Surging)-\d+-(.+?)-\d{8,14}Z$", clip_id)
    if m:
        return m.group(2)
    parts = clip_id.split("-")
    if len(parts) >= 3:
        return parts[2]
    return ""


def lookup_geo(camera: str, geo: dict) -> dict:
    if camera in geo:
        return geo[camera]
    cam_l = camera.lower()
    for key, info in geo.items():
        if cam_l == key.lower() or cam_l.startswith(key.lower()):
            return info
    for key in CAMERA_PREFIX:
        if key in cam_l:
            return geo.get(key, {})
    return {}


def parse_clip_id(clip_id: str, geo: dict) -> dict:
    m = re.match(
        r"^(Plunging|Spilling|Surging)-(\d+)-([^-]+(?:_[^-]+)*?)-(.+)$",
        clip_id,
    )
    camera = camera_from_clip_id(clip_id)
    info = lookup_geo(camera, geo)
    if not m:
        return {
            "clip_id": clip_id,
            "camera": camera,
            "site": info.get("site", "?"),
            "site_name": info.get("site_name", ""),
            "country": info.get("country", ""),
            "lat": info.get("lat", ""),
            "lon": info.get("lon", ""),
        }
    btype, idx, _cam, ts = m.groups()
    if not camera:
        camera = _cam
        info = lookup_geo(camera, geo)
    return {
        "clip_id": clip_id,
        "breaking_type": btype,
        "index": idx,
        "camera": camera,
        "timestamp": ts,
        "site": info.get("site", "?"),
        "site_name": info.get("site_name", ""),
        "country": info.get("country", ""),
        "lat": info.get("lat", ""),
        "lon": info.get("lon", ""),
    }


def collect_set_a_stems(extracted_root: Path) -> set[str]:
    """Match clip_id to Set_A mp4 stems. Do not walk JPG frames."""
    stems: set[str] = set()
    if not extracted_root.exists():
        return stems
    for site_dir in sorted(extracted_root.glob("Set_A_site_*")):
        if not site_dir.is_dir():
            continue
        for p in site_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() == ".mp4":
                stems.add(p.stem)
    return stems


def apply_geo_and_set_a(row: dict, geo: dict, set_a_stems: set[str]) -> dict:
    clip_id = (row.get("clip_id") or "").strip()
    camera = (row.get("camera") or camera_from_clip_id(clip_id)).strip()
    info = lookup_geo(camera, geo)
    if info:
        row["camera"] = camera or row.get("camera", "")
        row["site"] = info.get("site", row.get("site", "?"))
        row["site_name"] = info.get("site_name", row.get("site_name", ""))
        row["country"] = info.get("country", row.get("country", ""))
        row["lat"] = info.get("lat", row.get("lat", ""))
        row["lon"] = info.get("lon", row.get("lon", ""))
    else:
        row.setdefault("site", "?")
        row["site"] = row.get("site") or "?"
    stem = clip_id
    row["has_set_a"] = bool(stem and stem in set_a_stems)
    if "has_set_b" not in row or row["has_set_b"] in ("", None):
        row["has_set_b"] = True
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set-b-dir", type=Path, default=Path("data/processed/WB_Set_B_jpg"))
    parser.add_argument("--era5-csv", type=Path, default=Path("data/vwbt/ERA5_offshore_wave_wind_by_clip.csv"))
    parser.add_argument("--figshare-json", type=Path, default=Path("data/vwbt/figshare_files.json"))
    parser.add_argument("--project-yaml", type=Path, default=Path("configs/project.yaml"))
    parser.add_argument("--extracted-dir", type=Path, default=Path("data/vwbt/extracted"))
    parser.add_argument("--output", type=Path, default=Path("data/vwbt/vwbt_master_metadata.csv"))
    parser.add_argument(
        "--rebuild-from-set-b",
        action="store_true",
        help="Rebuild from Set_B folder names instead of updating the existing CSV",
    )
    args = parser.parse_args()

    geo = load_camera_geo(args.project_yaml)
    print("Collecting Set_A mp4 stems (*.mp4 under Set_A_site_* only)...")
    set_a_stems = collect_set_a_stems(args.extracted_dir)
    print(f"  Set_A mp4 stems: {len(set_a_stems)}")

    fieldnames: list[str] | None = None
    rows: list[dict] = []

    if args.output.exists() and not args.rebuild_from_set_b:
        with args.output.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        print(f"Updating existing metadata: {len(rows)} rows")
        for row in rows:
            apply_geo_and_set_a(row, geo, set_a_stems)
    else:
        era5_lookup = {}
        if args.era5_csv.exists():
            with args.era5_csv.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    key = row.get("clip_id") or row.get("folder") or row.get("name", "")
                    if key:
                        era5_lookup[key] = row

        if args.set_b_dir.exists():
            for name in sorted(os.listdir(args.set_b_dir)):
                clip_dir = args.set_b_dir / name
                if not clip_dir.is_dir():
                    continue
                meta = parse_clip_id(name, geo)
                meta["n_frames"] = ""  # do not walk JPG frames
                meta["has_set_b"] = True
                apply_geo_and_set_a(meta, geo, set_a_stems)
                env = era5_lookup.get(name, {})
                for k, v in env.items():
                    if k not in meta:
                        meta[f"era5_{k}"] = v
                rows.append(meta)

    if not rows:
        print("No clips found.")
        return

    extra_keys = []
    for r in rows:
        for k in r:
            if fieldnames is None or k not in fieldnames:
                extra_keys.append(k)
    if fieldnames is None:
        preferred = [
            "breaking_type", "camera", "clip_id", "country", "has_set_a", "has_set_b",
            "index", "lat", "lon", "n_frames", "site", "site_name", "timestamp",
        ]
        all_keys = sorted({k for r in rows for k in r})
        fieldnames = [k for k in preferred if k in all_keys] + [k for k in all_keys if k not in preferred]
    else:
        for k in extra_keys:
            if k not in fieldnames:
                fieldnames.append(k)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    n_set_a = sum(1 for r in rows if str(r.get("has_set_a")).lower() in ("true", "1"))
    n_unknown = sum(1 for r in rows if (r.get("site") or "?") == "?")
    n_lat = sum(1 for r in rows if r.get("lat") not in ("", None))
    print(f"Wrote {n} clips to {args.output}")
    print(f"  has_set_a=True: {n_set_a}")
    print(f"  site=?: {n_unknown}")
    print(f"  lat filled: {n_lat}")
    from collections import Counter
    print("  site counts:", dict(Counter((r.get("site") or "?") for r in rows)))

    if args.figshare_json.exists():
        data = json.loads(args.figshare_json.read_text(encoding="utf-8"))
        summary = args.output.parent / "figshare_download_status.json"
        status = []
        raw_dir = Path("data/vwbt/raw")
        for f in data.get("files", []):
            dest = raw_dir / f["name"]
            status.append({
                "name": f["name"],
                "size_bytes": f.get("size"),
                "downloaded": dest.exists(),
                "local_bytes": dest.stat().st_size if dest.exists() else 0,
            })
        summary.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"Download status: {summary}")


if __name__ == "__main__":
    main()
