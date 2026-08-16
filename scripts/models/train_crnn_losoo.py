"""Leave-one-camera-out CRNN training for VWBT Set_B.

Groups clips by camera ID (extracted from folder name) rather than
geographic site, since actual VWBT camera names don't map cleanly to the
6 paper sites in the public release.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml

# Reuse existing CRNN demo
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from train_crnn_demo import eval_epoch, load_index, train_epoch  # noqa: E402
from crnn_model import DecoderRNN, ResCNNEncoder, build_transform, make_loader  # noqa: E402

import torch
import torch.optim as optim
from sklearn.metrics import accuracy_score


def infer_camera(folder: str) -> str:
    """Extract camera ID from VWBT folder name.

    Examples:
      'Plunging-0001-oakisland_east-20250508125617Z' -> 'oakisland_east'
      'Spilling-0500-xishawan_c4-20240904220900Z' -> 'xishawan_c4'
    """
    # Pattern: {Type}-{Index}-{Camera}-{Timestamp}
    parts = folder.split("-", 3)
    if len(parts) >= 3:
        return parts[2]
    # Fallback: find the camera segment
    m = re.search(r'-([a-z_]+[a-z])-\d{8,14}[ZT]', folder, re.I)
    if m:
        return m.group(1)
    return folder


def camera_to_group(camera: str) -> str:
    """Group camera variants into broader groups for LOCO validation."""
    # Strip camera number suffix (e.g. xishawan_c4 -> xishawan)
    base = re.sub(r'_[cw]\d+$', '', camera)
    # Strip direction suffix (east/west/south/north)
    base = re.sub(r'_(east|west|south|north)$', '', base)
    # Strip location suffixes for US cameras
    base = re.sub(r'_(hampton_inn|pier|sheraton|caldwell|prls)$', '', base)
    return base


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    data_path = root / cfg["set_b_flat"]
    out_dir = root / "outputs" / "leave_one_site_out"
    out_dir.mkdir(parents=True, exist_ok=True)

    folders, labels, le = load_index(data_path, cfg["classes"], cfg.get("demo_max_clips"), seed=42)
    by_camera: dict[str, list] = {}
    for f, y in zip(folders, labels):
        cam = camera_to_group(infer_camera(f))
        by_camera.setdefault(cam, ([], []))
        by_camera[cam][0].append(f)
        by_camera[cam][1].append(y)

    cameras = sorted(by_camera.keys())
    print(f"Cameras: {cameras}")
    for c in cameras:
        print(f"  {c}: {len(by_camera[c][0])} clips")

    results = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # GPU throttling: limit VRAM to configured fraction
    if device.type == "cuda" and cfg.get("gpu_memory_fraction"):
        frac = float(cfg["gpu_memory_fraction"])
        torch.cuda.set_per_process_memory_fraction(frac)
        print(f"Device: {device} (VRAM limited to {frac*100:.0f}%)")
    else:
        print(f"Device: {device}")
    frames = list(range(cfg["begin_frame"], cfg["end_frame"] + 1, cfg["skip_frame"]))
    transform = build_transform(cfg["res_size"])

    for held_out in cameras:
        train_f, train_y, valid_f, valid_y = [], [], [], []
        for cam, (ff, yy) in by_camera.items():
            if cam == held_out:
                valid_f, valid_y = ff, yy
            else:
                train_f.extend(ff)
                train_y.extend(yy)
        if len(valid_f) < 5 or len(train_f) < 10:
            print(f"Skip camera {held_out}: insufficient data (valid={len(valid_f)}, train={len(train_f)})")
            continue

        train_loader = make_loader(str(data_path), train_f, train_y, frames, transform, cfg["batch_size"], True, 0, device, drop_last=True)
        valid_loader = make_loader(str(data_path), valid_f, valid_y, frames, transform, cfg["batch_size"], False, 0, device, drop_last=False)

        cnn = ResCNNEncoder(1024, 768, 0.3, 512).to(device)
        rnn = DecoderRNN(512, 3, 512, 256, 0.3, cfg["num_classes"]).to(device)
        params = list(cnn.fc1.parameters()) + list(cnn.bn1.parameters())
        params += list(cnn.fc2.parameters()) + list(cnn.bn2.parameters())
        params += list(cnn.fc3.parameters()) + list(rnn.parameters())
        optimizer = optim.Adam(params, lr=cfg["learning_rate"])

        for epoch in range(args.epochs):
            train_epoch(cnn, rnn, device, train_loader, optimizer)
        _, acc = eval_epoch(cnn, rnn, device, valid_loader)
        results.append({"held_out_camera": held_out, "valid_acc": acc, "n_valid": len(valid_f), "n_train": len(train_f)})
        print(f"Camera {held_out}: acc={acc:.2%} (valid={len(valid_f)}, train={len(train_f)})")

    (out_dir / "losoo_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results: {out_dir / 'losoo_metrics.json'}")


if __name__ == "__main__":
    main()
