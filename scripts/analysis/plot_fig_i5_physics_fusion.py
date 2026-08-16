"""Plot-only: physics-fusion 7-camera bar chart from physics_loco_metrics.json.

Does not retrain or overwrite locked_results_v1 / losoo_metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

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
    cams = [row["held_out_camera"] for row in results]
    fusion = np.array([float(row["valid_acc"]) * 100 for row in results])
    majority = np.array([float(row["majority_acc"]) * 100 for row in results])
    chance = 100.0 / 3.0

    use_science_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(cams))
    w = 0.36
    ax.bar(x - w / 2, fusion, w, color="#1565c0", label="Physics-fusion LOCO acc")
    ax.bar(x + w / 2, majority, w, color="#90a4ae", label="Held-out majority baseline")
    ax.axhline(chance, color="k", ls="--", lw=0.9, label="3-class chance (33.3%)")
    if data.get("locked_video_loco_mean") is not None:
        ax.axhline(
            float(data["locked_video_loco_mean"]) * 100,
            color="#c62828",
            ls=":",
            lw=1.0,
            label=f"Locked video LOCO mean ({100 * float(data['locked_video_loco_mean']):.1f}%)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cams, rotation=25, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("(a) Per-camera physics fusion vs majority / chance")
    ax.legend(fontsize=7, loc="upper right")
    mean_f = float(data.get("mean_fusion_acc") or np.mean(fusion / 100.0))
    fig.suptitle(
        f"I5 | Physics–video fusion LOCO (7 cameras; mean fusion {100 * mean_f:.1f}%)",
        fontweight="bold",
    )
    fig.tight_layout()
    out = fig_dir / "fig_i5_physics_fusion.png"
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure I5 saved: {out}")
    return out


if __name__ == "__main__":
    plot_fig_i5()
