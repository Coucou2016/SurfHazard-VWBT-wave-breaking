"""Sensitivity of BHI to the D_type revision — small sample only (not 9000 clips).

Reports locked BHI = cv_y + λ1 g_gap + λ2 o_offshore (d_type was identically 0)
versus BHI with foam-pattern D_type on ~70 clips (10 per camera group).
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bhi import compute_bhi_from_frames  # noqa: E402
from project_paths import resolve_project_root  # noqa: E402


def camera_group(camera: str) -> str:
    c = (camera or "").lower()
    for g in ("currituck", "jennette", "oakisland", "horace", "tmmc", "huangcuo", "xishawan"):
        if g in c:
            return g
    return "other"


def index_set_b_clip_dirs(extracted: Path) -> dict[str, Path]:
    """Map clip_id -> folder. Stop at clip dirs so JPG frames are not walked."""
    import os
    idx: dict[str, Path] = {}
    if not extracted.exists():
        return idx
    for site_dir in sorted(extracted.glob("Set_B_site_*")):
        for dirpath, dirnames, _filenames in os.walk(site_dir):
            name = Path(dirpath).name
            if name.startswith(("Plunging-", "Spilling-", "Surging-")):
                idx[name] = Path(dirpath)
                dirnames[:] = []
    return idx


def resolve_clip_dir(clip_id: str, flat_root: Path, extracted_index: dict[str, Path]) -> Path | None:
    flat = flat_root / clip_id
    if flat.is_dir() and (flat / "frame_000001.jpg").exists():
        return flat
    return extracted_index.get(clip_id)


def load_frames(clip_dir: Path, max_frames: int = 60) -> list:
    import cv2
    frames = []
    for i in range(1, max_frames + 1):
        fp = clip_dir / f"frame_{i:06d}.jpg"
        if not fp.exists():
            break
        # cv2.imread fails on Windows non-ASCII paths; imdecode does not
        data = np.fromfile(str(fp), dtype=np.uint8)
        if data.size == 0:
            continue
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--bhi-csv", type=Path, default=Path("outputs/bhi/bhi_features.csv"))
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("outputs/analysis/bhi_dtype_sensitivity.json"))
    parser.add_argument("--out-md", type=Path, default=Path("outputs/analysis/bhi_dtype_revision.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = resolve_project_root(cfg, args.config)
    data_path = root / cfg["set_b_flat"]
    extracted_index = index_set_b_clip_dirs(root / "data" / "vwbt" / "extracted")
    print(f"Indexed {len(extracted_index)} Set_B clip dirs under extracted/ (JPG walk skipped)")
    lam_g = float(cfg["lambda_gap"])
    lam_o = float(cfg["lambda_offshore"])
    lam_d = float(cfg["lambda_dtype"])

    with args.bhi_csv.open(encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    by_g: dict[str, list] = defaultdict(list)
    for r in all_rows:
        by_g[camera_group(r.get("camera", ""))].append(r)

    rng = random.Random(args.seed)
    sample = []
    groups = ["currituck", "jennette", "oakisland", "horace", "tmmc", "huangcuo", "xishawan"]
    for g in groups:
        pool = [
            r for r in by_g.get(g, [])
            if resolve_clip_dir(r["clip_id"], data_path, extracted_index) is not None
        ]
        rng.shuffle(pool)
        sample.extend(pool[: args.per_group])

    hsv_lo = tuple(cfg["foam_hsv_lower"])
    hsv_hi = tuple(cfg["foam_hsv_upper"])

    recs = []
    for r in sample:
        clip = r["clip_id"]
        clip_dir = resolve_clip_dir(clip, data_path, extracted_index)
        if clip_dir is None:
            continue
        frames = load_frames(clip_dir, cfg.get("sample_frames", 60))
        if len(frames) < 3:
            continue
        comp = compute_bhi_from_frames(
            frames,
            breaking_type=r.get("breaking_type"),
            lambda_gap=lam_g,
            lambda_offshore=lam_o,
            lambda_dtype=lam_d,
            n_bins=cfg["n_crossshore_bins"],
            offshore_fraction=cfg["offshore_fraction"],
            hsv_lower=hsv_lo,
            hsv_upper=hsv_hi,
            min_foam_area=cfg["min_foam_area_px"],
        )
        cv_y = float(r["cv_y"])
        g_gap = float(r["g_gap"])
        o_off = float(r["o_offshore"])
        bhi_old = cv_y + lam_g * g_gap + lam_o * o_off  # locked: d_type=0
        bhi_csv = float(r["bhi"])
        recs.append({
            "clip_id": clip,
            "camera": r.get("camera", ""),
            "camera_group": camera_group(r.get("camera", "")),
            "cv_y": round(cv_y, 6),
            "g_gap": round(g_gap, 6),
            "o_offshore": round(o_off, 6),
            "d_type_old": 0.0,
            "d_type_new": round(comp.d_type, 6),
            "bhi_csv": round(bhi_csv, 6),
            "bhi_old_reconstructed": round(bhi_old, 6),
            "bhi_new": round(bhi_old + lam_d * comp.d_type, 6),
            "delta_bhi": round(lam_d * comp.d_type, 6),
        })

    d_new = np.array([x["d_type_new"] for x in recs]) if recs else np.array([])
    delta = np.array([x["delta_bhi"] for x in recs]) if recs else np.array([])
    by_cam = {}
    for g in groups:
        sub = [x for x in recs if x["camera_group"] == g]
        if not sub:
            continue
        by_cam[g] = {
            "n": len(sub),
            "mean_d_type_new": round(float(np.mean([x["d_type_new"] for x in sub])), 4),
            "mean_delta_bhi": round(float(np.mean([x["delta_bhi"] for x in sub])), 4),
            "mean_bhi_old": round(float(np.mean([x["bhi_old_reconstructed"] for x in sub])), 4),
            "mean_bhi_new": round(float(np.mean([x["bhi_new"] for x in sub])), 4),
        }

    locked_mean = float(np.mean([float(r["bhi"]) for r in all_rows])) if all_rows else None
    out = {
        "definition": (
            "D_type = 0.5 * (alongshore entropy of binned column foam fractions "
            "+ temporal entropy of per-frame foam-coverage histogram). "
            "A single VWBT class label no longer zeros D_type."
        ),
        "n_locked_rows": len(all_rows),
        "locked_bhi_mean": round(locked_mean, 4) if locked_mean is not None else None,
        "note_locked": (
            "Locked BHI (mean 1.1401) used d_type=0 for all 9000 clips, so "
            "BHI = cv_y + 0.3*g_gap + 0.25*o_offshore. This sample does NOT "
            "replace the locked 9000-clip mean."
        ),
        "lambda_dtype": lam_d,
        "n_sample": len(recs),
        "per_group_requested": args.per_group,
        "seed": args.seed,
        "sample_mean_d_type_new": round(float(np.mean(d_new)), 4) if len(d_new) else None,
        "sample_mean_delta_bhi": round(float(np.mean(delta)), 4) if len(delta) else None,
        "sample_mean_bhi_old": round(float(np.mean([x["bhi_old_reconstructed"] for x in recs])), 4) if recs else None,
        "sample_mean_bhi_new": round(float(np.mean([x["bhi_new"] for x in recs])), 4) if recs else None,
        "by_camera_group": by_cam,
        "clips": recs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [
        "# BHI D_type revision",
        "",
        "## Why the old D_type was identically zero",
        "",
        "The original formula treated `D_type` as Shannon entropy of VWBT breaking-type",
        "fractions. Each clip has **one** class label (Spilling / Plunging / Surging), so",
        "`scripts/features/bhi.py` set `d_type = 0` whenever `breaking_type` was known.",
        "That zeroed the λ3 term for all 9,000 BHI rows. Locked BHI mean **1.1401** is",
        "therefore `cv_y + 0.3·g_gap + 0.25·o_offshore`.",
        "",
        "## New definition (foam-pattern diversity)",
        "",
        "Computed inside `compute_bhi_from_frames` from the foam masks already built for",
        "CV_y / G_gap / O_offshore:",
        "",
        "1. **Alongshore entropy** — bin the time-mean mask into 20 alongshore columns;",
        "   Shannon entropy of foam-fraction mass, normalized by `log(20)`.",
        "2. **Temporal entropy** — histogram of per-frame foam coverage (8 bins on [0,1]);",
        "   Shannon entropy normalized by `log(8)`.",
        "",
        "`D_type = 0.5 · (alongshore + temporal)`, range [0, 1].",
        "A single VWBT class label is **not** used to zero this term.",
        "",
        "## Sample sensitivity (not a 9,000-clip recompute)",
        "",
        f"- Sample size: **{len(recs)}** clips (target {args.per_group} per camera group).",
        f"- Locked 9,000-clip BHI mean (unchanged): **{locked_mean:.4f}**." if locked_mean else "- Locked mean unavailable.",
        f"- Sample mean D_type (new): **{out['sample_mean_d_type_new']}**",
        f"- Sample mean ΔBHI = λ3·D_type (λ3={lam_d}): **{out['sample_mean_delta_bhi']}**",
        f"- Sample mean BHI old → new: **{out['sample_mean_bhi_old']} → {out['sample_mean_bhi_new']}**",
        "",
        "| Camera group | n | mean D_type | mean ΔBHI | BHI old | BHI new |",
        "|--------------|---|-------------|-----------|---------|---------|",
    ]
    for g, s in by_cam.items():
        md.append(
            f"| {g} | {s['n']} | {s['mean_d_type_new']:.4f} | {s['mean_delta_bhi']:.4f} | "
            f"{s['mean_bhi_old']:.4f} | {s['mean_bhi_new']:.4f} |"
        )
    md += [
        "",
        "A full 9,000-clip recompute is **blocked** (GPU/time). Do not replace locked BHI 1.1401",
        "until that run is done. JSON details: `outputs/analysis/bhi_dtype_sensitivity.json`.",
        "",
    ]
    args.out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {args.out_json} and {args.out_md} (n={len(recs)})")


if __name__ == "__main__":
    main()
