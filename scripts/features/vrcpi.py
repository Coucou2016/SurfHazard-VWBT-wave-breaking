"""Video-based Rip Current Potential Index (vRCPI) with environmental factors."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class vRCPIResult:
    vrcpi: float
    bhi_norm: float
    wave_height_norm: float
    wave_period_norm: float
    tide_range_norm: float
    wind_offshore_norm: float


def _norm_clip(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def compute_vrcpi(
    bhi: float,
    wave_height: float | None = None,
    wave_period: float | None = None,
    tide_range: float | None = None,
    wind_offshore: float | None = None,
    weights: dict[str, float] | None = None,
) -> vRCPIResult:
    """Combine BHI with ERA5/tide/wind factors into vRCPI in [0,1] scale."""
    w = weights or {
        "bhi": 0.4,
        "wave_height": 0.2,
        "wave_period": 0.15,
        "tide_range": 0.15,
        "wind_offshore": 0.10,
    }
    bhi_n = _norm_clip(bhi, 0.0, 2.0)
    wh_n = _norm_clip(wave_height or 0.0, 0.0, 4.0)
    tp_n = _norm_clip(wave_period or 0.0, 4.0, 14.0)
    tide_n = _norm_clip(tide_range or 0.0, 0.0, 3.0)
    wind_n = _norm_clip(wind_offshore or 0.0, 0.0, 15.0)

    vrcpi = (
        w.get("bhi", 0.4) * bhi_n
        + w.get("wave_height", 0.2) * wh_n
        + w.get("wave_period", 0.15) * tp_n
        + w.get("tide_range", 0.15) * tide_n
        + w.get("wind_offshore", 0.10) * wind_n
    )
    return vRCPIResult(
        vrcpi=vrcpi,
        bhi_norm=bhi_n,
        wave_height_norm=wh_n,
        wave_period_norm=tp_n,
        tide_range_norm=tide_n,
        wind_offshore_norm=wind_n,
    )
