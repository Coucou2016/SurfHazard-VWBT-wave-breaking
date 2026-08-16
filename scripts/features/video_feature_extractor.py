"""Comprehensive video feature extraction for BHI/vRCPI pipeline.

Extracts from video:
  - timex (time-exposure) image
  - variance image
  - foam/whitewater mask (per-frame)
  - optical flow (Farneback)
  - alongshore breaking probability profile
  - breaking gap detection
  - BHI components

Works with both individual videos and frame directories.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def load_frames_from_dir(frame_dir: Path, max_frames: int = 60) -> list[np.ndarray]:
    """Load frames from a directory of JPG/PNG images."""
    frames = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for fp in sorted(frame_dir.glob(ext)):
            img = cv2.imread(str(fp))
            if img is not None:
                frames.append(img)
            if len(frames) >= max_frames:
                break
        if frames:
            break
    return frames


def load_frames_from_video(video_path: Path, n_frames: int = 30) -> list[np.ndarray]:
    """Extract n_frames uniformly from video file."""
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


def compute_timex(frames: list[np.ndarray]) -> np.ndarray:
    """Time-exposure (max projection) image."""
    stack = np.stack(frames, axis=0).astype(np.float32)
    return np.max(stack, axis=0).astype(np.uint8)


def compute_variance_map(frames: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise temporal variance map (colormapped)."""
    stack = np.stack(frames, axis=0).astype(np.float32)
    var = np.var(stack, axis=0)
    var_norm = (var / (var.max() + 1e-8) * 255).astype(np.uint8)
    return cv2.applyColorMap(var_norm, cv2.COLORMAP_JET)


def segment_foam_mask(frame_bgr: np.ndarray,
                      hsv_lower: tuple = (0, 0, 180),
                      hsv_upper: tuple = (180, 60, 255),
                      min_area: int = 50) -> np.ndarray:
    """Binary foam/whitewater mask."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == i] = 255
        mask = cleaned
    return mask


def compute_optical_flow(frames: list[np.ndarray]) -> dict:
    """Farneback optical flow on consecutive frame pairs."""
    if len(frames) < 2:
        return {"mean_magnitude": 0.0, "mean_vy": 0.0, "mean_vx": 0.0}

    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    mags, vys, vxs = [], [], []

    for i in range(len(gray_frames) - 1):
        flow = cv2.calcOpticalFlowFarneback(
            gray_frames[i], gray_frames[i + 1], None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        vx, vy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(vx**2 + vy**2)
        mags.append(float(np.mean(mag)))
        vys.append(float(np.mean(vy)))
        vxs.append(float(np.mean(vx)))

    return {
        "mean_magnitude": float(np.mean(mags)) if mags else 0.0,
        "mean_vy": float(np.mean(vys)) if vys else 0.0,
        "mean_vx": float(np.mean(vxs)) if vxs else 0.0,
    }


def compute_alongshore_breaking_profile(foam_masks: list[np.ndarray],
                                         n_bins: int = 20) -> dict:
    """Compute alongshore-breaking intensity profile from foam masks."""
    if not foam_masks:
        return {"profile": [], "cv_alongshore": 0.0, "gap_fraction": 0.0}

    # Temporal mean
    stack = np.stack([m.astype(np.float32) / 255.0 for m in foam_masks], axis=0)
    mean_mask = np.mean(stack, axis=0)
    h, w = mean_mask.shape

    # Cross-shore bins
    edges = np.linspace(0, h, n_bins + 1, dtype=int)
    p_bar = np.zeros(n_bins)
    for i in range(n_bins):
        p_bar[i] = float(np.mean(mean_mask[edges[i]:edges[i+1], :]))

    # Alongshore CV
    col_means = np.mean(mean_mask > 0.1, axis=0)
    cv_along = float(np.std(col_means) / (np.mean(col_means) + 1e-8))
    gap_frac = float(np.mean(col_means < 0.05))

    return {
        "profile": p_bar.tolist(),
        "cv_alongshore": cv_along,
        "gap_fraction": gap_frac,
    }


def compute_bhi_components(foam_masks: list[np.ndarray],
                            n_bins: int = 20,
                            lambda_gap: float = 0.3,
                            lambda_offshore: float = 0.25) -> dict:
    """Compute BHI components from foam masks."""
    if not foam_masks:
        return {"bhi": 0.0, "cv_y": 0.0, "g_gap": 0.0, "o_offshore": 0.0}

    stack = np.stack([m.astype(np.float32) / 255.0 for m in foam_masks], axis=0)
    mean_mask = np.mean(stack, axis=0)
    h, w = mean_mask.shape

    edges = np.linspace(0, h, n_bins + 1, dtype=int)
    p_bar = np.zeros(n_bins)
    for i in range(n_bins):
        p_bar[i] = float(np.mean(mean_mask[edges[i]:edges[i+1], :]))

    # CV of cross-shore profile
    mu = float(np.mean(p_bar))
    cv_y = float(np.std(p_bar) / (mu + 1e-8)) if mu > 0.01 else 0.0

    # Gap: fraction of alongshore columns with low breaking
    col_frac = np.mean(mean_mask > 0.1, axis=0)
    g_gap = float(np.mean(col_frac < 0.15))

    # Offshore contrast
    k = max(1, int(h * 0.3))
    offshore = float(np.mean(mean_mask[:k, :]))
    nearshore = float(np.mean(mean_mask[-k:, :]))
    o_offshore = max(0.0, offshore - nearshore)

    bhi = cv_y + lambda_gap * g_gap + lambda_offshore * o_offshore

    return {
        "bhi": bhi,
        "cv_y": cv_y,
        "g_gap": g_gap,
        "o_offshore": o_offshore,
        "p_bar_mean": float(np.mean(p_bar)),
        "p_bar_max": float(np.max(p_bar)),
    }


def process_single(source: Path, output_dir: Path, config: dict) -> dict | None:
    """Process a single video or frame directory."""
    is_dir = source.is_dir()
    name = source.name if is_dir else source.stem

    # Load frames
    if is_dir:
        frames = load_frames_from_dir(source)
    else:
        frames = load_frames_from_video(source, config.get("n_frames", 30))

    if len(frames) < 3:
        return None

    out_sub = output_dir / name
    out_sub.mkdir(parents=True, exist_ok=True)

    # Compute timex and variance
    timex = compute_timex(frames)
    var_map = compute_variance_map(frames)
    cv2.imwrite(str(out_sub / "timex.jpg"), timex)
    cv2.imwrite(str(out_sub / "variance.jpg"), var_map)

    # Foam masks
    hsv_lo = tuple(config.get("hsv_lower", (0, 0, 180)))
    hsv_hi = tuple(config.get("hsv_upper", (180, 60, 255)))
    foam_masks = [segment_foam_mask(f, hsv_lo, hsv_hi) for f in frames]

    # Optical flow
    flow = compute_optical_flow(frames)

    # BHI
    bhi = compute_bhi_components(
        foam_masks,
        n_bins=config.get("n_bins", 20),
        lambda_gap=config.get("lambda_gap", 0.3),
        lambda_offshore=config.get("lambda_offshore", 0.25),
    )

    # Alongshore profile
    alongshore = compute_alongshore_breaking_profile(foam_masks)

    # Save foam mean mask
    stack = np.stack([m.astype(np.float32) / 255.0 for m in foam_masks], axis=0)
    mean_foam = (np.mean(stack, axis=0) * 255).astype(np.uint8)
    cv2.imwrite(str(out_sub / "foam_mean.jpg"), mean_foam)

    return {
        "source": str(source),
        "name": name,
        "n_frames": len(frames),
        **{f"flow_{k}": v for k, v in flow.items()},
        **{f"bhi_{k}": v for k, v in bhi.items()},
        **{f"as_{k}": v for k, v in alongshore.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Video file, frame directory, or root with subdirectories")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/video_features"))
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--batch", action="store_true",
                        help="Process all subdirectories under --input")
    parser.add_argument("--n-frames", type=int, default=30)
    parser.add_argument("--max-items", type=int, default=None)
    args = parser.parse_args()

    cfg = {}
    if args.config.exists():
        import yaml
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cfg.setdefault("n_frames", args.n_frames)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    if args.batch:
        items = sorted(d for d in args.input.iterdir() if d.is_dir())
        if args.max_items:
            items = items[:args.max_items]
        print(f"Batch processing {len(items)} directories from {args.input}")
        for i, item in enumerate(items):
            result = process_single(item, args.output_dir, cfg)
            if result:
                results.append(result)
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(items)}")
    else:
        result = process_single(args.input, args.output_dir, cfg)
        if result:
            results.append(result)

    # Write results
    if results:
        out_csv = args.output_dir / "video_features.csv"
        keys = sorted(results[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            import csv as csv_mod
            w = csv_mod.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        print(f"Wrote {len(results)} entries to {out_csv}")

        summary = {
            "n_processed": len(results),
            "mean_bhi": float(np.mean([r["bhi_bhi"] for r in results])),
            "std_bhi": float(np.std([r["bhi_bhi"] for r in results])),
        }
        (args.output_dir / "feature_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
