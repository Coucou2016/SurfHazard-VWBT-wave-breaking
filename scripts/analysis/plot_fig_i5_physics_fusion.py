"""Plot Fig. 6: matched 5-epoch video-only vs video-physics fusion LOCO bars.

Reads outputs/innovation/physics_loco_metrics.json (written by
train_crnn_physics_loco.py --compare). Does not retrain and does not
overwrite locked_results_v1 / losoo_metrics.json.

Fallback: if the metrics file has no video-only rows (older fusion-only
run), plots fusion vs majority as before and prints a note.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from innovation_common import root
from plot_style import FIG_DPI, use_science_style


def plot_fig_i5(metrics_path: Path | None = None, fig_dir: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = root()
    metrics_path = metrics_path or (r / "outputs/innovation/physics_loco_metrics.json")
    fig_dir = fig_dir or (r / "outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    results = data["results"]

    by_cam: dict[str, dict[str, float]] = {}
    for row in results:
        cam = row["held_out_camera"]
        slot = by_cam.setdefault(cam, {"majority": float(row["majority_acc"]) * 100})
        if row.get("video_only"):
            slot["video"] = float(row["valid_acc"]) * 100
        else:
            slot["fusion"] = float(row["valid_acc"]) * 100

    cams = sorted(by_cam)
    majority = np.array([by_cam[c]["majority"] for c in cams])
    fusion = np.array([by_cam[c].get("fusion", np.nan) for c in cams])
    video = np.array([by_cam[c].get("video", np.nan) for c in cams])
    has_video = not np.all(np.isnan(video))
    chance = 100.0 / 3.0

    use_science_style()
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    x = np.arange(len(cams))
    if has_video:
        w = 0.27
        ax.bar(x - w, video, w, color="#6a3d9a", label="Video-only (5 epochs)")
        ax.bar(x, fusion, w, color="#1565c0", label="Video-physics fusion (5 epochs)")
        ax.bar(x + w, majority, w, color="#90a4ae", label="Held-out majority baseline")
        mv = float(np.nanmean(video))
        mf = float(np.nanmean(fusion))
        title_note = f"mean video {mv:.1f}% vs fusion {mf:.1f}%"
    else:
        w = 0.36
        ax.bar(x - w / 2, fusion, w, color="#1565c0", label="Video-physics fusion (5 epochs)")
        ax.bar(x + w / 2, majority, w, color="#90a4ae", label="Held-out majority baseline")
        title_note = f"mean fusion {float(np.nanmean(fusion)):.1f}% (video-only arm pending)"
        print("  NOTE: no video-only rows found; plotted fusion-only fallback.")
    ax.axhline(chance, color="k", ls="--", lw=0.9, label="3-class chance (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cams, rotation=25, ha="right")
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7.5, loc="upper right", ncols=2 if has_video else 1)
    fig.suptitle(f"Matched-schedule leave-one-camera-out comparison ({title_note})", fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "fig_i5_physics_fusion.png"
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved: {out}")
    return out


if __name__ == "__main__":
    plot_fig_i5()
