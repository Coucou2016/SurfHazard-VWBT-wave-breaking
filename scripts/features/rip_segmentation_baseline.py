"""Simple rip current segmentation baseline (threshold + morphology)."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def segment_rip_channel(frame_bgr: np.ndarray) -> np.ndarray:
    """Detect darker, smoother channels between breaking zones."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    # Low texture + moderate brightness often indicates rip channel
    lap = cv2.Laplacian(blur, cv2.CV_64F)
    texture = np.abs(lap)
    tex_norm = texture / (texture.max() + 1e-8)
    dark_smooth = (blur < np.percentile(blur, 40)) & (tex_norm < 0.3)
    mask = (dark_smooth.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"Cannot read {args.image}")
    mask = segment_rip_channel(img)
    out = args.output or args.image.with_suffix(".rip_mask.png")
    cv2.imwrite(str(out), mask)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
