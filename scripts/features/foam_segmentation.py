"""Foam/whitewater segmentation baseline for shore video."""
from __future__ import annotations

import cv2
import numpy as np


def segment_foam_bgr(
    frame_bgr: np.ndarray,
    hsv_lower: tuple[int, int, int] = (0, 0, 180),
    hsv_upper: tuple[int, int, int] = (180, 60, 255),
    min_area: int = 50,
    adaptive: bool = True,
) -> np.ndarray:
    """Return binary mask (uint8 0/255) of foam/whitewater pixels.

    If adaptive=True, uses per-frame brightness-adaptive V threshold
    (P88 of V channel, clamped to [140, 200]) combined with S<50.
    Falls back to fixed hsv_lower/hsv_upper if adaptive=False.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if adaptive:
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        v_thresh = np.percentile(v, 88)
        v_thresh = max(min(v_thresh, 200), 140)
        foam_mask = (v > v_thresh) & (s < 50)
        mask = (foam_mask * 255).astype(np.uint8)
    else:
        mask = cv2.inRange(hsv, np.array(hsv_lower), np.array(hsv_upper))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    if min_area > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        cleaned = np.zeros_like(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                cleaned[labels == i] = 255
        mask = cleaned
    return mask


def breaking_probability_map(
    mask: np.ndarray,
    n_bins: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-shore (row-wise) mean breaking probability P_b_bar and bin centers."""
    h, w = mask.shape[:2]
    edges = np.linspace(0, h, n_bins + 1, dtype=int)
    p_bar = np.zeros(n_bins, dtype=np.float64)
    centers = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        row_slice = mask[edges[i] : edges[i + 1], :]
        centers[i] = 0.5 * (edges[i] + edges[i + 1]) / h
        p_bar[i] = float(np.mean(row_slice > 0)) if row_slice.size else 0.0
    return p_bar, centers


def temporal_mean_mask(masks: list[np.ndarray]) -> np.ndarray:
    if not masks:
        raise ValueError("masks list is empty")
    stack = np.stack([m.astype(np.float32) / 255.0 for m in masks], axis=0)
    mean = np.mean(stack, axis=0)
    return (mean * 255).astype(np.uint8)
