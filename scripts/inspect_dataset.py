"""Inspect VWBT Set_B clips: counts, sample montage, label distribution."""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from PIL import Image


def parse_label(folder_name: str, classes: list[str]) -> str | None:
    for c in classes:
        if folder_name.startswith(c + "-"):
            return c
    return None


def collect_clips(flat_root: Path, classes: list[str]) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    for p in sorted(flat_root.iterdir()):
        if not p.is_dir():
            continue
        label = parse_label(p.name, classes)
        if label:
            items.append((label, p))
    return items


def plot_montage(samples: list[tuple[str, Path]], out_path: Path, frame_idx: int = 30) -> None:
    n = len(samples)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes_flat = [axes] if n == 1 else (axes.flatten() if hasattr(axes, "flatten") else [axes])
    for ax, (label, folder) in zip(axes_flat, samples):
        img_path = folder / f"frame_{frame_idx:06d}.jpg"
        if not img_path.exists():
            img_path = sorted(folder.glob("frame_*.jpg"))[0]
        ax.imshow(Image.open(img_path))
        ax.set_title(f"{label}\n{folder.name[:28]}...", fontsize=8)
        ax.axis("off")
    for ax in axes_flat[len(samples) :]:
        ax.axis("off")
    fig.suptitle("VWBT-9000 Set_B sample clips (mid frame)", fontsize=12)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved montage: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    flat = root / cfg["set_b_flat"]
    out_dir = root / cfg["inspect_dir"]

    clips = collect_clips(flat, cfg["classes"])
    if not clips:
        raise SystemExit(f"No clips under {flat}. Run scripts/prepare_set_b_flat.py first.")

    labels = [c[0] for c in clips]
    counts = Counter(labels)
    print("=== VWBT Set_B clip statistics ===")
    print(f"Total clips: {len(clips)}")
    for name in cfg["classes"]:
        print(f"  {name}: {counts.get(name, 0)}")

    random.seed(args.seed)
    picked: list[tuple[str, Path]] = []
    by_label: dict[str, list[Path]] = {}
    for label, path in clips:
        by_label.setdefault(label, []).append(path)
    per_class = max(1, args.samples // len(cfg["classes"]))
    for label in cfg["classes"]:
        pool = by_label.get(label, [])
        picked.extend((label, p) for p in random.sample(pool, min(per_class, len(pool))))
    picked = picked[: args.samples]

    plot_montage(picked, out_dir / "sample_montage.png")

    summary = out_dir / "dataset_summary.txt"
    summary.write_text(
        "\n".join(
            [
                "VWBT-9000 Set_B (local subset)",
                f"Flat root: {flat}",
                f"Total clips: {len(clips)}",
                *[f"{k}: {v}" for k, v in sorted(counts.items())],
            ]
        ),
        encoding="utf-8",
    )
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
