"""Full 9000-clip BHI recompute with foam-pattern D_type (does not overwrite locked CSV).

Reads frames from data/processed/WB_Set_B_jpg (junctions) or data/vwbt/extracted/Set_B_*.
Writes outputs/bhi/bhi_features_dtype_rev.csv + progress JSON. Locked 1.1401 stays untouched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bhi import compute_bhi_from_frames  # noqa: E402
from project_paths import resolve_project_root  # noqa: E402
from vrcpi import compute_vrcpi  # noqa: E402


def parse_clip_name(name: str) -> dict:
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
        data = np.fromfile(str(fp), dtype=np.uint8)
        if data.size == 0:
            continue
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is not None:
            frames.append(img)
    return frames


def index_extracted(extracted: Path) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for site_dir in sorted(extracted.glob("Set_B*")):
        for dirpath, dirnames, filenames in os.walk(site_dir):
            if "frame_000001.jpg" in filenames:
                name = Path(dirpath).name
                if name.startswith(("Plunging-", "Spilling-", "Surging-")):
                    idx[name] = Path(dirpath)
                    dirnames.clear()
    return idx


def load_era5(csv_path: Path) -> dict:
    if not csv_path.exists():
        return {}
    lookup = {}
    with csv_path.open(encoding="utf-8-sig", errors="replace") as f:
        for row in csv.DictReader(f):
            key = row.get("filename") or row.get("clip_id") or ""
            if key:
                lookup[key] = row
                lookup[key.replace(".mp4", "")] = row
    return lookup


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--out-csv", type=Path, default=Path("outputs/bhi/bhi_features_dtype_rev.csv"))
    parser.add_argument("--progress", type=Path, default=Path("outputs/bhi/bhi_dtype_rev_progress.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = resolve_project_root(cfg, args.config)
    flat = root / cfg["set_b_flat"]
    extracted = root / "data/vwbt/extracted"
    era5 = load_era5(root / cfg["era5_csv"])
    hsv_lo = tuple(cfg["foam_hsv_lower"])
    hsv_hi = tuple(cfg["foam_hsv_upper"])

    print("Indexing clip dirs...")
    idx: dict[str, Path] = {}
    if flat.exists():
        for d in flat.iterdir():
            if d.is_dir() and (d / "frame_000001.jpg").exists():
                idx[d.name] = d
    if len(idx) < 1000:
        print(f"Flat has {len(idx)}; indexing extracted...")
        idx.update(index_extracted(extracted))
    clips = sorted(idx.keys())
    if args.max_clips:
        clips = clips[: args.max_clips]
    print(f"Clips to process: {len(clips)}")

    done: set[str] = set()
    rows: list[dict] = []
    if args.resume and args.out_csv.exists():
        with args.out_csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        done = {r["clip_id"] for r in rows}
        print(f"Resuming with {len(done)} done")

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    errors = 0
    for i, clip in enumerate(clips):
        if clip in done:
            continue
        try:
            frames = load_frames(idx[clip], cfg.get("sample_frames", 60))
            if len(frames) < 3:
                errors += 1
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
            vrcpi = compute_vrcpi(comp.bhi, wh, tp, weights=cfg.get("vrcpi_weights"))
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
            print(f"Error {clip}: {exc}")

        n_done = len(rows)
        if n_done and n_done % args.checkpoint_every == 0:
            write_csv(args.out_csv, rows)
            elapsed = time.time() - t0
            rate = n_done / max(elapsed, 1e-6)
            eta_h = (len(clips) - n_done) / max(rate, 1e-6) / 3600
            prog = {
                "n_done": n_done,
                "n_total": len(clips),
                "errors": errors,
                "rate_per_sec": round(rate, 3),
                "eta_hours": round(eta_h, 2),
                "d_type_mean": round(float(np.mean([float(r["d_type"]) for r in rows])), 4),
                "bhi_mean": round(float(np.mean([float(r["bhi"]) for r in rows])), 4),
            }
            args.progress.write_text(json.dumps(prog, indent=2), encoding="utf-8")
            print(f"Checkpoint {n_done}/{len(clips)} rate={rate:.2f}/s eta={eta_h:.1f}h "
                  f"d_type_mean={prog['d_type_mean']} bhi_mean={prog['bhi_mean']}")

    write_csv(args.out_csv, rows)
    if rows:
        dvals = [float(r["d_type"]) for r in rows]
        bvals = [float(r["bhi"]) for r in rows]
        summary = {
            "n": len(rows),
            "errors": errors,
            "d_type_mean": float(np.mean(dvals)),
            "d_type_std": float(np.std(dvals)),
            "bhi_mean": float(np.mean(bvals)),
            "bhi_std": float(np.std(bvals)),
            "locked_bhi_mean_reference": 1.1401,
            "note": "Does not replace outputs/bhi/bhi_features.csv or locked_results_v1",
        }
        args.progress.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {len(rows)} rows -> {args.out_csv}")
        print(json.dumps(summary, indent=2))
    else:
        print("No clips processed.")


if __name__ == "__main__":
    main()
