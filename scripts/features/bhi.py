"""Breaking Heterogeneity Index (BHI) computation.

BHI = CV_y(P_b_bar) + λ1*G_gap + λ2*O_offshore + λ3*D_type

Components:
  CV_y(P_b_bar)  - coefficient of variation of cross-shore breaking probability profile
  G_gap          - normalized spatial gap in alongshore breaking coverage
  O_offshore     - offshore vs nearshore breaking contrast
  D_type         - foam-pattern diversity from the clip's own masks (NOT VWBT class entropy)

D_type definition (2026-08 revision):
  Each VWBT clip carries a single breaking-type label, so Shannon entropy of
  {Spilling, Plunging, Surging} is identically 0 and must not be used.
  D_type is instead the mean of:
    (1) alongshore entropy of column foam fractions (binned), and
    (2) temporal entropy of per-frame foam-coverage histogram.
  Both terms are normalized Shannon entropies in [0, 1].
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from foam_segmentation import breaking_probability_map, segment_foam_bgr, temporal_mean_mask


@dataclass
class BHIComponents:
    cv_y: float
    g_gap: float
    o_offshore: float
    d_type: float
    bhi: float
    p_bar: np.ndarray


def cv_along_profile(p_bar: np.ndarray, eps: float = 1e-8) -> float:
    mu = float(np.mean(p_bar))
    if mu < eps:
        return 0.0
    return float(np.std(p_bar) / (mu + eps))


def gap_metric(mask: np.ndarray, threshold: float = 0.15) -> float:
    """Fraction of alongshore columns with low breaking activity (normalized 0-1)."""
    col_frac = np.mean(mask > 0, axis=0)
    low = col_frac < threshold
    return float(np.mean(low))


def offshore_contrast(
    p_bar: np.ndarray,
    offshore_fraction: float = 0.3,
) -> float:
    """Contrast between offshore (upper rows) and nearshore breaking probability."""
    n = len(p_bar)
    k = max(1, int(n * offshore_fraction))
    offshore = float(np.mean(p_bar[-k:]))
    nearshore = float(np.mean(p_bar[:k]))
    return max(0.0, offshore - nearshore)


def type_diversity(type_counts: dict[str, int]) -> float:
    """Shannon entropy normalized to [0,1] for an explicit type-count dict.

    Kept for optional multi-clip aggregation. Do not pass a single VWBT label
    as type_counts — that path is identically zero and is no longer used for
    per-clip BHI.
    """
    total = sum(type_counts.values())
    if total == 0:
        return 0.0
    probs = [c / total for c in type_counts.values() if c > 0]
    if len(probs) <= 1:
        return 0.0
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)
    return float(entropy / math.log(len(probs)))


def alongshore_foam_entropy(mask: np.ndarray, n_bins: int = 20, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy of alongshore (column) foam-fraction bins.

    High values: foam spread across many alongshore bins (heterogeneous pattern).
    Low values: foam concentrated in few bins, or no foam.
    """
    if mask.size == 0:
        return 0.0
    col_frac = np.mean(mask > 0, axis=0)
    w = col_frac.shape[0]
    edges = np.linspace(0, w, n_bins + 1, dtype=int)
    mass = np.array([
        float(np.mean(col_frac[edges[i]:edges[i + 1]])) if edges[i + 1] > edges[i] else 0.0
        for i in range(n_bins)
    ], dtype=np.float64)
    total = float(mass.sum())
    if total < eps:
        return 0.0
    p = mass / total
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    ent = float(-np.sum(p * np.log(p + eps)))
    return float(ent / math.log(n_bins))


def temporal_foam_entropy(masks: list[np.ndarray], n_bins: int = 8, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy of the per-frame foam-coverage histogram."""
    if not masks:
        return 0.0
    coverages = np.array([float(np.mean(m > 0)) for m in masks], dtype=np.float64)
    hist, _ = np.histogram(coverages, bins=n_bins, range=(0.0, 1.0))
    total = float(hist.sum())
    if total < eps:
        return 0.0
    p = hist.astype(np.float64) / total
    p = p[p > 0]
    if p.size <= 1:
        return 0.0
    ent = float(-np.sum(p * np.log(p + eps)))
    return float(ent / math.log(n_bins))


def foam_pattern_diversity(masks: list[np.ndarray], mean_mask: np.ndarray) -> float:
    """D_type from spatial + temporal foam-pattern entropy (mean of the two)."""
    d_along = alongshore_foam_entropy(mean_mask)
    d_time = temporal_foam_entropy(masks)
    return float(0.5 * (d_along + d_time))


def compute_bhi_from_frames(
    frames_bgr: list[np.ndarray],
    breaking_type: str | None = None,
    type_counts: dict[str, int] | None = None,
    lambda_gap: float = 0.3,
    lambda_offshore: float = 0.25,
    lambda_dtype: float = 0.2,
    n_bins: int = 20,
    offshore_fraction: float = 0.3,
    hsv_lower: tuple[int, int, int] = (0, 0, 180),
    hsv_upper: tuple[int, int, int] = (180, 60, 255),
    min_foam_area: int = 50,
) -> BHIComponents:
    # breaking_type is accepted for API compatibility but must not zero D_type.
    _ = breaking_type
    masks = [
        segment_foam_bgr(f, hsv_lower, hsv_upper, min_foam_area) for f in frames_bgr
    ]
    mean_mask = temporal_mean_mask(masks)
    p_bar, _ = breaking_probability_map(mean_mask, n_bins=n_bins)

    cv_y = cv_along_profile(p_bar)
    g_gap = gap_metric(mean_mask)
    o_off = offshore_contrast(p_bar, offshore_fraction)

    # Always compute foam-pattern D_type from masks. Optional type_counts is
    # only blended in when it encodes a *distribution* (2+ types), never when
    # it would collapse to 0 because the clip has one VWBT class label.
    d_type = foam_pattern_diversity(masks, mean_mask)
    if type_counts and sum(1 for v in type_counts.values() if v > 0) > 1:
        d_type = 0.5 * (d_type + type_diversity(type_counts))

    bhi = cv_y + lambda_gap * g_gap + lambda_offshore * o_off + lambda_dtype * d_type
    return BHIComponents(
        cv_y=cv_y,
        g_gap=g_gap,
        o_offshore=o_off,
        d_type=d_type,
        bhi=bhi,
        p_bar=p_bar,
    )
