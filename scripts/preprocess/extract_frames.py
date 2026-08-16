"""Extract frames, timex, variance maps from video."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def compute_timex(frames: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(frames, axis=0).astype(np.float32)
    return np.max(stack, axis=0).astype(np.uint8)


def compute_variance(frames: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(frames, axis=0).astype(np.float32)
    var = np.var(stack, axis=0)
    var_norm = (var / (var.max() + 1e-8) * 255).astype(np.uint8)
    return cv2.applyColorMap(var_norm, cv2.COLORMAP_JET)


def process_video(video_path: Path, out_dir: Path, fps_sample: float = 2.0) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(native_fps / fps_sample)))
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            frames.append(frame)
            cv2.imwrite(str(out_dir / f"frame_{len(frames):06d}.jpg"), frame)
        idx += 1
    cap.release()
    if frames:
        cv2.imwrite(str(out_dir / "timex.jpg"), compute_timex(frames))
        cv2.imwrite(str(out_dir / "variance.jpg"), compute_variance(frames))
    print(f"{video_path.name}: {len(frames)} frames -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    process_video(args.video, args.output, args.fps)


if __name__ == "__main__":
    main()
