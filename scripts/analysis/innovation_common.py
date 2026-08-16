"""Shared helpers for I1–I4 innovation analyses.

Paths resolve via scripts/project_paths.py. Tide timestamps from NOAA CO-OPS
were downloaded with time_zone=gmt; clip_id suffixes are UTC (trailing Z).
"""
from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from project_paths import repo_root  # noqa: E402

G = 9.81
TYPES = ("Plunging", "Spilling", "Surging")
TYPE_ORDINAL = {"Spilling": 0, "Plunging": 1, "Surging": 2}

# Battjes (1974) ξ thresholds commonly applied to ξ_b; we use them on ξ₀
# and also report the 0.4 / 2.0 variant.
XI_BATTJES = (0.5, 3.3)
XI_ALT = (0.4, 2.0)

# Assumed shore-normal (meteorological FROM, deg). Not surveyed GPS.
# Documented as assumed in I3 output.
SHORE_NORMAL_FROM_DEG = {
    "currituck": 90.0,   # east-facing Outer Banks
    "jennette": 90.0,
    "oakisland": 180.0,  # south-facing
    "horace": 145.0,     # Gulf-facing Mustang Island ~SE
    "tmmc": 270.0,       # west-facing Point Reyes
    "huangcuo": 135.0,   # Taiwan Strait ~SE
    "xishawan": 135.0,
}

CAMERA_TO_STATION = {
    "currituck_hampton_inn": "duck_frf_currituck",
    "jennette_north": "oregon_inlet_jennette",
    "jennette_south": "oregon_inlet_jennette",
    "oakisland_east": "southport_oakisland",
    "oakisland_west": "southport_oakisland",
    "horace_caldwell": "port_aransas_horace",
    "tmmc_prls": "point_reyes_tmmc",
}

GROUP_TO_STATION = {
    "currituck": "duck_frf_currituck",
    "jennette": "oregon_inlet_jennette",
    "oakisland": "southport_oakisland",
    "horace": "port_aransas_horace",
    "tmmc": "point_reyes_tmmc",
}

US_GROUPS = frozenset(GROUP_TO_STATION)


def root() -> Path:
    return repo_root(Path(__file__))


def infer_camera(folder: str) -> str:
    parts = folder.split("-", 3)
    if len(parts) >= 3:
        return parts[2]
    m = re.search(r"-([a-z_]+[a-z])-\d{8,14}[ZT]", folder, re.I)
    return m.group(1) if m else folder


def camera_to_group(camera: str) -> str:
    base = re.sub(r"_[cw]\d+$", "", camera)
    base = re.sub(r"_(east|west|south|north)$", "", base)
    base = re.sub(r"_(hampton_inn|pier|sheraton|caldwell|prls)$", "", base)
    return base


def parse_clip_dt(clip_id: str) -> datetime | None:
    ts = clip_id.rsplit("-", 1)[-1]
    if ts.endswith("Z") and len(ts) >= 15:
        try:
            return datetime.strptime(ts[:14], "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def parse_rip_ts(ts: str) -> datetime | None:
    if not ts:
        return None
    s = ts.replace("-", "").replace(":", "").replace("T", "")
    if s.endswith("Z"):
        s = s[:-1]
    s = s[:14]
    try:
        return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    names = fieldnames or list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=names, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def fnum(x, default=float("nan")) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def nanmean(a) -> float:
    x = np.asarray(a, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else float("nan")


def nanmedian(a) -> float:
    x = np.asarray(a, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else float("nan")


def nanstd(a) -> float:
    x = np.asarray(a, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x, ddof=1)) if x.size > 1 else float("nan")


def wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def wave_obliquity_deg(wave_from_deg: float, group: str) -> float:
    sn = SHORE_NORMAL_FROM_DEG.get(group)
    if sn is None or not np.isfinite(wave_from_deg):
        return float("nan")
    return abs(wrap_deg(wave_from_deg - sn))


def deep_water_L0(tp: float) -> float:
    if not np.isfinite(tp) or tp <= 0:
        return float("nan")
    return G * tp * tp / (2.0 * math.pi)


def iribarren_xi0(hs: float, tp: float, tan_beta: float) -> float:
    L0 = deep_water_L0(tp)
    if not np.isfinite(hs) or not np.isfinite(L0) or hs <= 0 or L0 <= 0:
        return float("nan")
    return float(tan_beta / math.sqrt(hs / L0))


def xi_to_type(xi: float, cuts: tuple[float, float] = XI_BATTJES) -> str | None:
    if not np.isfinite(xi):
        return None
    lo, hi = cuts
    if xi < lo:
        return "Spilling"
    if xi < hi:
        return "Plunging"
    return "Surging"


def auroc_safe(y, s) -> float | None:
    yt = np.asarray(y, dtype=int)
    ys = np.asarray(s, dtype=float)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if yt.size < 8 or len(set(yt.tolist())) < 2:
        return None
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(yt, ys))
    except Exception:
        return None


def auprc_safe(y, s) -> float | None:
    yt = np.asarray(y, dtype=int)
    ys = np.asarray(s, dtype=float)
    m = np.isfinite(ys)
    yt, ys = yt[m], ys[m]
    if yt.size < 8 or len(set(yt.tolist())) < 2:
        return None
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(yt, ys))
    except Exception:
        return None


def spearman(x, y) -> tuple[float, float]:
    from scipy.stats import spearmanr
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan"), float("nan")
    r = spearmanr(a[m], b[m])
    return float(r.statistic), float(r.pvalue)


def mannwhitney(a, b) -> tuple[float, float]:
    from scipy.stats import mannwhitneyu
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size < 5 or y.size < 5:
        return float("nan"), float("nan")
    st = mannwhitneyu(x, y, alternative="two-sided")
    return float(st.statistic), float(st.pvalue)


def permutation_mean_diff(a, b, n_perm: int = 2000, seed: int = 42) -> dict:
    """Two-sided permutation test for mean(a) - mean(b)."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size < 5 or y.size < 5:
        return {"diff": float("nan"), "p": float("nan"), "n_perm": n_perm}
    obs = float(x.mean() - y.mean())
    pooled = np.concatenate([x, y])
    n1 = x.size
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        rng.shuffle(pooled)
        d = float(pooled[:n1].mean() - pooled[n1:].mean())
        if abs(d) >= abs(obs):
            count += 1
    return {"diff": obs, "p": (count + 1) / (n_perm + 1), "n_perm": n_perm, "n_a": int(x.size), "n_b": int(y.size)}


def load_tide_series(root_path: Path) -> dict[str, dict]:
    """Return station_key -> {t_sec, eta, times} from tide_station_manifest.json."""
    man = json.loads((root_path / "data/tides/tide_station_manifest.json").read_text(encoding="utf-8"))
    out = {}
    for key, meta in man.get("stations", {}).items():
        fpath = root_path / meta["file"]
        rows = read_csv(fpath)
        t_sec = []
        eta = []
        times = []
        for r in rows:
            raw = (r.get("t") or "").strip()
            if not raw:
                continue
            try:
                dt = datetime.strptime(raw, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except ValueError:
                try:
                    dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
            v = fnum(r.get("v"))
            if not np.isfinite(v):
                continue
            times.append(dt)
            t_sec.append(dt.timestamp())
            eta.append(v)
        t_arr = np.asarray(t_sec, dtype=float)
        e_arr = np.asarray(eta, dtype=float)
        order = np.argsort(t_arr)
        t_arr, e_arr = t_arr[order], e_arr[order]
        highs = _local_extrema(e_arr, mode="max", min_sep=8)
        lows = _local_extrema(e_arr, mode="min", min_sep=8)
        out[key] = {
            "meta": meta,
            "t_sec": t_arr,
            "eta": e_arr,
            "high_idx": highs,
            "low_idx": lows,
        }
    return out


def _local_extrema(y: np.ndarray, mode: str, min_sep: int) -> np.ndarray:
    idx = []
    for i in range(1, len(y) - 1):
        if mode == "max" and y[i] >= y[i - 1] and y[i] > y[i + 1]:
            cand = True
        elif mode == "min" and y[i] <= y[i - 1] and y[i] < y[i + 1]:
            cand = True
        else:
            cand = False
        if not cand:
            continue
        if not idx or i - idx[-1] >= min_sep:
            idx.append(i)
        elif (mode == "max" and y[i] > y[idx[-1]]) or (mode == "min" and y[i] < y[idx[-1]]):
            idx[-1] = i
    return np.asarray(idx, dtype=int)


def interp_eta(series: dict, dt: datetime) -> float:
    t = dt.timestamp()
    ts, eta = series["t_sec"], series["eta"]
    if t < ts[0] or t > ts[-1]:
        return float("nan")
    return float(np.interp(t, ts, eta))


def tidal_phase(series: dict, dt: datetime) -> dict:
    """Phase 0 at preceding high water, ~0.5 at low, 1 at next high (M2-like)."""
    t = dt.timestamp()
    ts = series["t_sec"]
    highs = series["high_idx"]
    if highs.size < 2 or t < ts[0] or t > ts[-1]:
        return {"eta": interp_eta(series, dt), "phase": float("nan"), "hours_from_high": float("nan")}
    t_high = ts[highs]
    j = int(np.searchsorted(t_high, t, side="right") - 1)
    if j < 0 or j >= len(t_high) - 1:
        return {"eta": interp_eta(series, dt), "phase": float("nan"), "hours_from_high": float("nan")}
    t0, t1 = float(t_high[j]), float(t_high[j + 1])
    span = t1 - t0
    phase = (t - t0) / span if span > 0 else float("nan")
    return {
        "eta": interp_eta(series, dt),
        "phase": float(phase),
        "hours_from_high": float((t - t0) / 3600.0),
        "cycle_hours": float(span / 3600.0),
    }


def tercile_labels(values: np.ndarray) -> tuple[np.ndarray, tuple[float, float]]:
    v = np.asarray(values, dtype=float)
    finite = v[np.isfinite(v)]
    if finite.size < 10:
        return np.array(["na"] * len(v), dtype=object), (float("nan"), float("nan"))
    q1, q2 = np.quantile(finite, [1 / 3, 2 / 3])
    lab = np.array(["na"] * len(v), dtype=object)
    m = np.isfinite(v)
    lab[m & (v <= q1)] = "low"
    lab[m & (v > q1) & (v <= q2)] = "mid"
    lab[m & (v > q2)] = "high"
    return lab, (float(q1), float(q2))


def phase_bin(phase: float) -> str:
    if not np.isfinite(phase):
        return "na"
    p = phase % 1.0
    # 0 and 1 = high water; 0.5 = low water
    if p < 0.125 or p >= 0.875:
        return "high_water"
    if 0.375 <= p < 0.625:
        return "low_water"
    if p < 0.375:
        return "ebb"
    return "flood"


def balanced_acc(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = TYPES) -> float:
    from sklearn.metrics import balanced_accuracy_score
    mask = [(a in labels and b in labels) for a, b in zip(y_true, y_pred)]
    yt = [a for a, m in zip(y_true, mask) if m]
    yp = [b for b, m in zip(y_pred, mask) if m]
    if len(yt) < 10:
        return float("nan")
    return float(balanced_accuracy_score(yt, yp))


def kappa_score(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = TYPES) -> float:
    from sklearn.metrics import cohen_kappa_score
    mask = [(a in labels and b in labels) for a, b in zip(y_true, y_pred)]
    yt = [a for a, m in zip(y_true, mask) if m]
    yp = [b for b, m in zip(y_pred, mask) if m]
    if len(yt) < 10:
        return float("nan")
    return float(cohen_kappa_score(yt, yp, labels=list(labels)))


def confusion(y_true: list[str], y_pred: list[str], labels: tuple[str, ...] = TYPES) -> list[list[int]]:
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred, labels=list(labels)).tolist()
