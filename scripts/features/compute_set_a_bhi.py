"""Extract and process VWBT Set_A videos for full-field BHI analysis.

Set_A contains original .mp4 videos (30s each) with complete field of view.
Process: extract frames -> timex -> variance -> optical flow -> foam mask -> BHI.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

# Add features module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "features"))
from bhi import compute_bhi_from_frames
from vrcpi import compute_vrcpi


def find_videos(set_a_dir: Path) -> list[Path]:
    """Find all .mp4 files in Set_A extracted directory."""
    videos = []
    for root, _dirs, files in os.walk(set_a_dir):
        for f in files:
            if f.lower().endswith(".mp4"):
                videos.append(Path(root) / f)
    return sorted(videos)


def parse_video_name(path: Path) -> dict:
    """Parse {Type}-{Index}-{Camera}-{Timestamp}.mp4"""
    name = path.stem
    parts = name.split("-", 3)
    meta = {"video_path": str(path), "clip_id": name}
    if len(parts) >= 4:
        meta["breaking_type"] = parts[0]
        meta["index"] = parts[1]
        meta["camera"] = parts[2]
        meta["timestamp"] = parts[3]
    return meta


def extract_frames_uniform(video_path: Path, n_frames: int = 30) -> list[np.ndarray]:
    """Extract n_frames uniformly from video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, min(n_frames, total), dtype=int)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def compute_optical_flow_offshore(frames: list[np.ndarray], n_offshore_rows: int = 50) -> dict:
    """Compute mean offshore optical flow component from top rows (seaward)."""
    if len(frames) < 2:
        return {"mean_offshore_flow": 0.0, "max_offshore_flow": 0.0, "offshore_flow_score": 0.0}

    h, w = frames[0].shape[:2]
    offshore_region = slice(0, min(n_offshore_rows, h))
    flow_magnitudes = []

    prev_gray = cv2.cvtColor(frames[0][offshore_region], cv2.COLOR_BGR2GRAY)
    for i in range(1, len(frames)):
        curr_gray = cv2.cvtColor(frames[i][offshore_region], cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        # Vertical component (positive = downward = offshore in typical view)
        vy = flow[..., 1]
        flow_magnitudes.append(float(np.mean(np.abs(vy))))
        prev_gray = curr_gray

    mean_flow = float(np.mean(flow_magnitudes)) if flow_magnitudes else 0.0
    max_flow = float(np.max(flow_magnitudes)) if flow_magnitudes else 0.0
    # Normalize to [0,1] for BHI input
    flow_score = min(1.0, mean_flow / 5.0)  # 5 px/frame threshold

    return {
        "mean_offshore_flow": mean_flow,
        "max_offshore_flow": max_flow,
        "offshore_flow_score": flow_score,
    }


def infer_site(camera: str) -> str:
    """Map camera name to site A-F."""
    cam_lower = camera.lower()
    site_map = {
        "currituck": "A", "jennette": "A",
        "oakisland": "B",
        "horace": "C",
        "tmmc": "D",
        "huangcuo": "E",
        "xishawan": "F",
    }
    for key, site in site_map.items():
        if key in cam_lower:
            return site
    return "?"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--set-a-dir", type=Path, default=Path("data/vwbt/extracted"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/set_a_bhi"))
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--n-frames", type=int, default=30)
    parser.add_argument("--site", default=None, help="Process specific site(s) e.g. A,D,E")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load ERA5 lookup
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    era5_path = root / cfg.get("era5_csv", "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv")
    era5_lookup = {}
    if era5_path.exists():
        with era5_path.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                key = row.get("clip_id") or row.get("folder") or row.get("name", "")
                if key:
                    era5_lookup[key] = row
                    era5_lookup[key.replace(".mp4", "")] = row

    # Find Set_A directories
    target_sites = set(args.site.split(",")) if args.site else None
    set_a_dirs = sorted(args.set_a_dir.glob("Set_A_site_*"))
    if target_sites:
        set_a_dirs = [d for d in set_a_dirs if d.name[-1] in target_sites]

    hsv_lo = tuple(cfg["foam_hsv_lower"])
    hsv_hi = tuple(cfg["foam_hsv_upper"])
    all_rows = []

    for site_dir in set_a_dirs:
        site = site_dir.name[-1]
        videos = find_videos(site_dir)
        if args.max_videos and len(all_rows) >= args.max_videos:
            break

        print(f"\nSite {site}: {len(videos)} videos in {site_dir.name}")

        for vi, vp in enumerate(videos):
            if args.max_videos and len(all_rows) >= args.max_videos:
                break

            meta = parse_video_name(vp)
            site_inferred = infer_site(meta.get("camera", ""))
            clip_id = meta["clip_id"]

            # Extract frames
            frames = extract_frames_uniform(vp, args.n_frames)
            if len(frames) < 3:
                print(f"  Skip {vp.name}: insufficient frames ({len(frames)})")
                continue

            # Compute BHI
            bhi_comp = compute_bhi_from_frames(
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

            # Compute optical flow
            flow = compute_optical_flow_offshore(frames)

            # Match ERA5
            env = era5_lookup.get(clip_id, {})
            wh = float(env.get("wave_height", env.get("swh", 0)) or 0)
            tp = float(env.get("wave_period", env.get("mwp", 0)) or 0)

            vrcpi_res = compute_vrcpi(bhi_comp.bhi, wh, tp, weights=cfg.get("vrcpi_weights"))

            all_rows.append({
                "clip_id": clip_id,
                "site": site_inferred,
                "camera": meta.get("camera", ""),
                "breaking_type": meta.get("breaking_type", ""),
                "timestamp": meta.get("timestamp", ""),
                "video_path": str(vp),
                "n_frames": len(frames),
                "cv_y": f"{bhi_comp.cv_y:.6f}",
                "g_gap": f"{bhi_comp.g_gap:.6f}",
                "o_offshore": f"{bhi_comp.o_offshore:.6f}",
                "d_type": f"{bhi_comp.d_type:.6f}",
                "bhi": f"{bhi_comp.bhi:.6f}",
                "vrcpi": f"{vrcpi_res.vrcpi:.6f}",
                "mean_offshore_flow": f"{flow['mean_offshore_flow']:.4f}",
                "offshore_flow_score": f"{flow['offshore_flow_score']:.4f}",
                "wave_height": f"{wh:.4f}",
                "wave_period": f"{tp:.4f}",
                "data_source": "Set_A_video",
            })

            if (vi + 1) % 10 == 0:
                print(f"  Processed {vi+1}/{len(videos)} videos")

    # Write output
    out_csv = args.output_dir / "set_a_bhi_features.csv"
    if all_rows:
        keys = sorted(all_rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nWrote {len(all_rows)} rows to {out_csv}")
        bhi_vals = [float(r["bhi"]) for r in all_rows]
        print(f"BHI stats: min={min(bhi_vals):.4f} max={max(bhi_vals):.4f} mean={sum(bhi_vals)/len(bhi_vals):.4f}")

        # Per-site summary
        by_site: dict[str, list[float]] = {}
        for r in all_rows:
            by_site.setdefault(r["site"], []).append(float(r["bhi"]))
        for site, vals in sorted(by_site.items()):
            print(f"  Site {site}: n={len(vals)} BHI_mean={np.mean(vals):.4f} BHI_std={np.std(vals):.4f}")

        summary = args.output_dir / "set_a_bhi_summary.json"
        summary.write_text(json.dumps({
            "n_videos": len(all_rows),
            "bhi_mean": float(np.mean(bhi_vals)),
            "bhi_std": float(np.std(bhi_vals)),
            "by_site": {s: {"n": len(v), "mean": float(np.mean(v)), "std": float(np.std(v))}
                       for s, v in by_site.items()},
        }, indent=2), encoding="utf-8")
        print(f"Summary: {summary}")
    else:
        print("No videos processed. Check Set_A extraction status.")


if __name__ == "__main__":
    main()
