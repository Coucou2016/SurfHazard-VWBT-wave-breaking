"""Batch BHI computation on VWBT Set_B clips."""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import yaml

# Allow imports from scripts/features
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "features"))

from bhi import compute_bhi_from_frames
from vrcpi import compute_vrcpi


def parse_clip_name(name: str) -> dict:
    """Parse {Type}-{Index}-{Camera}-{Timestamp}."""
    parts = name.split("-", 3)
    out = {"clip_id": name}
    if len(parts) >= 4:
        out["breaking_type"] = parts[0]
        out["index"] = parts[1]
        out["camera"] = parts[2]
        out["timestamp"] = parts[3]
    return out


def load_frames(clip_dir: Path, max_frames: int = 60) -> list:
    frames = []
    for i in range(1, max_frames + 1):
        fp = clip_dir / f"frame_{i:06d}.jpg"
        if not fp.exists():
            break
        img = cv2.imread(str(fp))
        if img is not None:
            frames.append(img)
    return frames


def load_era5_lookup(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    lookup = {}
    with csv_path.open(encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # ERA5 CSV uses "filename" column (BOM-stripped by utf-8-sig)
            # Values look like "Plunging-0001-cam-20240101Z.mp4"
            key = (row.get("filename") or row.get("clip_id") or row.get("folder")
                   or row.get("name") or row.get("﻿filename") or "")
            if key:
                lookup[key] = row
                # Also index without .mp4 extension
                lookup[key.replace(".mp4", "")] = row
    return lookup


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def load_done_clips(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {row["clip_id"] for row in csv.DictReader(f) if row.get("clip_id")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Skip clips already in output CSV")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: <output_dir>/bhi_features.csv). "
             "Use a separate file for D_type revision so locked results are not overwritten.",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    data_path = root / cfg["set_b_flat"]
    out_dir = root / cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    era5 = load_era5_lookup(root / cfg["era5_csv"])
    max_clips = args.max_clips or cfg.get("max_clips")

    clips = sorted(
        d for d in os.listdir(data_path)
        if (data_path / d).is_dir() and d[0].isalpha()
    )
    if max_clips:
        clips = clips[:max_clips]

    hsv_lo = tuple(cfg["foam_hsv_lower"])
    hsv_hi = tuple(cfg["foam_hsv_upper"])
    out_csv = args.output_csv if args.output_csv else (out_dir / "bhi_features.csv")
    if not out_csv.is_absolute():
        out_csv = root / out_csv
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_clips(out_csv) if args.resume else set()
    rows: list[dict] = []
    if args.resume and out_csv.exists():
        with out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    skipped = 0
    errors = 0
    for i, clip in enumerate(clips):
        if clip in done:
            skipped += 1
            continue
        clip_dir = data_path / clip
        try:
            frames = load_frames(clip_dir, cfg.get("sample_frames", 60))
            if len(frames) < 3:
                continue
            meta = parse_clip_name(clip)
            comp = compute_bhi_from_frames(
                frames,
                breaking_type=meta.get("breaking_type"),
                lambda_gap=cfg["lambda_gap"],
                lambda_offshore=cfg["lambda_offshore"],
                lambda_dtype=cfg["lambda_dtype"],
                n_bins=cfg["n_crossshore_bins"],
                offshore_fraction=cfg["offshore_fraction"],
                hsv_lower=hsv_lo,
                hsv_upper=hsv_hi,
                min_foam_area=cfg["min_foam_area_px"],
            )
            env = era5.get(clip, {})
            wh = float(env.get("wave_height", env.get("swh", 0)) or 0)
            tp = float(env.get("wave_period", env.get("mwp", 0)) or 0)
            vrcpi = compute_vrcpi(
                comp.bhi, wh, tp, weights=cfg.get("vrcpi_weights")
            )
            rows.append({
                "clip_id": clip,
                "breaking_type": meta.get("breaking_type", ""),
                "camera": meta.get("camera", ""),
                "cv_y": f"{comp.cv_y:.6f}",
                "g_gap": f"{comp.g_gap:.6f}",
                "o_offshore": f"{comp.o_offshore:.6f}",
                "d_type": f"{comp.d_type:.6f}",
                "bhi": f"{comp.bhi:.6f}",
                "vrcpi": f"{vrcpi.vrcpi:.6f}",
                "wave_height": f"{wh:.4f}",
                "wave_period": f"{tp:.4f}",
                "n_frames": len(frames),
            })
        except Exception as exc:
            errors += 1
            print(f"Error on {clip}: {exc}")
        if len(rows) and len(rows) % args.checkpoint_every == 0:
            write_csv(out_csv, rows)
            print(f"Checkpoint: {len(rows)} rows saved")
        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{len(clips)} clips (skipped={skipped}, errors={errors})")

    if rows:
        write_csv(out_csv, rows)
        print(f"Wrote {len(rows)} rows to {out_csv}")
        bhi_vals = [float(r["bhi"]) for r in rows]
        print(f"BHI stats: min={min(bhi_vals):.4f} max={max(bhi_vals):.4f} mean={sum(bhi_vals)/len(bhi_vals):.4f}")
    else:
        print("No clips processed.")


if __name__ == "__main__":
    main()
