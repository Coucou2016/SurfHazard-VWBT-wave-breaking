"""Stage B: Compute per-clip image quality metrics for all 9,000 VWBT clips.

Output: qa_metrics_9000.csv with brightness, contrast, blur, entropy, foam_frac, etc.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "features"))
from foam_segmentation import segment_foam_bgr


def compute_frame_qa(frame_bgr: np.ndarray) -> dict:
    """Compute QA metrics for a single frame."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Brightness
    brightness_mean = float(np.mean(gray))
    brightness_std = float(np.std(gray))

    # Contrast (RMS contrast)
    contrast = brightness_std / (brightness_mean + 1e-8)

    # Blur (Laplacian variance)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    blur_laplacian = float(np.var(lap))

    # Entropy
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist / hist.sum()
    entropy = float(-np.sum(hist * np.log2(hist + 1e-12)))

    # Saturation
    saturation_mean = float(np.mean(hsv[:, :, 1]))

    # Value (brightness in HSV)
    v_mean = float(np.mean(hsv[:, :, 2]))

    # Glare fraction (V > 240)
    glare_frac = float(np.mean(hsv[:, :, 2] > 240))

    # Dark fraction (V < 30)
    dark_frac = float(np.mean(hsv[:, :, 2] < 30))

    # Foam fraction (adaptive)
    foam_mask = segment_foam_bgr(frame_bgr, adaptive=True)
    foam_frac = float(np.mean(foam_mask > 0))

    # Sky fraction (top 20% rows, very bright + low saturation)
    h_top = max(1, gray.shape[0] // 5)
    sky_region = hsv[:h_top, :, :]
    sky_mask = (sky_region[:, :, 2] > 200) & (sky_region[:, :, 1] < 30)
    sky_frac = float(np.mean(sky_mask))

    return {
        "brightness_mean": brightness_mean,
        "brightness_std": brightness_std,
        "contrast": contrast,
        "blur_laplacian": blur_laplacian,
        "entropy": entropy,
        "saturation_mean": saturation_mean,
        "v_mean": v_mean,
        "glare_frac": glare_frac,
        "dark_frac": dark_frac,
        "foam_frac": foam_frac,
        "sky_frac": sky_frac,
    }


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/WB_Set_B_jpg"))
    parser.add_argument("--output", type=Path, default=Path("outputs/audit/qa_metrics_9000.csv"))
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--sample-frames", type=int, default=5,
                        help="Number of frames per clip to sample for QA")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clips = sorted(d for d in args.data_dir.iterdir() if d.is_dir() and d.name[0].isalpha())
    if args.max_clips:
        clips = clips[:args.max_clips]

    fieldnames = [
        "clip_id", "n_frames_qa", "n_frames_total",
        "brightness_mean", "brightness_std", "contrast",
        "blur_laplacian", "entropy", "saturation_mean", "v_mean",
        "glare_frac", "dark_frac", "foam_frac", "sky_frac",
        "usable", "quality_flag",
    ]
    rows = []

    for i, clip_dir in enumerate(clips):
        # Load sample frames
        frames = []
        frame_paths = sorted(clip_dir.glob("frame_*.jpg"))
        total_frames = len(frame_paths)
        sample_indices = np.linspace(0, total_frames - 1, min(args.sample_frames, total_frames), dtype=int)
        for idx in sample_indices:
            img = cv2.imread(str(frame_paths[idx]))
            if img is not None:
                frames.append(img)

        if not frames:
            continue

        # Compute per-frame QA and average
        qa_list = [compute_frame_qa(f) for f in frames]
        avg_qa = {k: float(np.mean([q[k] for q in qa_list])) for k in qa_list[0]}

        # Quality flag
        flags = []
        if avg_qa["dark_frac"] > 0.5:
            flags.append("DARK")
        if avg_qa["glare_frac"] > 0.3:
            flags.append("GLARE")
        if avg_qa["blur_laplacian"] < 10:
            flags.append("BLURRY")
        if avg_qa["entropy"] < 3:
            flags.append("LOW_CONTRAST")
        usable = len(flags) == 0

        row = {
            "clip_id": clip_dir.name,
            "n_frames_qa": len(frames),
            "n_frames_total": total_frames,
            **{k: f"{v:.6f}" for k, v in avg_qa.items()},
            "usable": int(usable),
            "quality_flag": "|".join(flags) if flags else "OK",
        }
        rows.append(row)

        if (i + 1) % 500 == 0:
            print(f"QA: {i+1}/{len(clips)} clips processed")

    # Write output
    with args.output.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_usable = sum(1 for r in rows if r["usable"] == "1")
    n_total = len(rows)
    print(f"\nQA complete: {n_total} clips, {n_usable} usable ({100*n_usable/max(1,n_total):.1f}%)")
    print(f"Output: {args.output}")

    # Flag summary
    from collections import Counter
    flag_counts = Counter()
    for r in rows:
        for f in r["quality_flag"].split("|"):
            if f and f != "OK":
                flag_counts[f] += 1
    for flag, count in flag_counts.most_common():
        print(f"  {flag}: {count} clips ({100*count/n_total:.1f}%)")


if __name__ == "__main__":
    main()
