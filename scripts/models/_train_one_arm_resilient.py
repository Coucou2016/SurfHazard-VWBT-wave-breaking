"""Resilient single-arm trainer with per-epoch checkpoint + auto-resume.

This host silently kills long-running python training processes (empty .err, no
traceback) after a shrinking wall-clock window. Because batch_size=4 keeps VRAM tiny
(<5 GB of 24 GB) and the GPU is cool, this is an external job-object limit, not OOM.
The robust workaround is to make training resumable: save model+optimizer+RNG state
after every epoch, and on restart pick up exactly where the previous (killed) process
stopped. A wrapper batch loop restarts this script until it finishes.

Determinism: with --seed 42 fixed and RNG state saved/restored per epoch, resuming
yields the same trajectory as an uninterrupted run. currituck video_only already
reproduced 0.6369 in two independent runs, confirming bit-level determinism of the
forward/eval path; per-epoch resume preserves the training trajectory.

Run:  python _train_one_arm_resilient.py --held-out currituck --arm video --epochs 5 --seed 42
Writes: outputs/innovation/_ckpt/<cam>_<arm>.pt  (deleted on success)
        appends one JSON line to outputs/innovation/physics_loco_compare_7cam_5ep_v2.ndjson
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "models"))
sys.path.insert(0, str(HERE))

import train_crnn_physics_loco as T  # noqa: E402
from crnn_model import DecoderRNN, ResCNNEncoder, build_transform  # noqa: E402
from project_paths import resolve_project_root  # noqa: E402
from train_crnn_losoo import camera_to_group, infer_camera  # noqa: E402

ROOT = Path(r"I:\Projects\20260522-Video-dataset-wave-breaking")
NDJSON = ROOT / "outputs" / "innovation" / "physics_loco_compare_7cam_5ep_v2.ndjson"
CKPT_DIR = ROOT / "outputs" / "innovation" / "_ckpt"


def _rss_mb() -> float:
    try:
        import os
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return -1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--held-out", required=True)
    ap.add_argument("--arm", choices=["video", "fusion"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    video_only = args.arm == "video"

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"{args.held_out}_{args.arm}.pt"

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = resolve_project_root(cfg, args.config)
    data_path = root / cfg["set_b_flat"]
    phys_raw = T.load_phys_raw(root / "outputs/innovation/clip_physics_covariates.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("CUDA required")

    meta = root / "data/vwbt/vwbt_master_metadata.csv"
    folders, labels, _le, _missing = T.load_index_from_csv(meta, data_path, cfg["classes"], check_exists=False)
    by_camera: dict[str, list] = {}
    for f, y in zip(folders, labels):
        cam = camera_to_group(infer_camera(f))
        by_camera.setdefault(cam, ([], []))
        by_camera[cam][0].append(f)
        by_camera[cam][1].append(y)

    held = args.held_out
    train_f, train_y, valid_f, valid_y = [], [], [], []
    for cam, (ff, yy) in by_camera.items():
        if cam == held:
            valid_f, valid_y = list(ff), list(yy)
        else:
            train_f.extend(ff)
            train_y.extend(yy)
    phys = T.standardize_phys_map(phys_raw, train_f)
    maj = T.majority_baseline(valid_y)

    frames = list(range(cfg["begin_frame"], cfg["end_frame"] + 1, cfg["skip_frame"]))
    transform = build_transform(cfg["res_size"])
    train_loader = T.make_loader(str(data_path), train_f, train_y, frames, phys, transform, cfg["batch_size"], True, device, True)
    valid_loader = T.make_loader(str(data_path), valid_f, valid_y, frames, phys, transform, cfg["batch_size"], False, device, False)

    # Deterministic init (matches monolithic run)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cnn = ResCNNEncoder(1024, 768, 0.3, 512).to(device)
    rnn = T.DecoderRNNFeat(512, 3, 512, 256, 0.3, cfg["num_classes"]).to(device)
    fuse = T.PhysicsFusionHead(len(T.PHYS_KEYS), 256, cfg["num_classes"], 0.3).to(device)
    params = list(cnn.fc1.parameters()) + list(cnn.bn1.parameters())
    params += list(cnn.fc2.parameters()) + list(cnn.bn2.parameters())
    params += list(cnn.fc3.parameters()) + list(rnn.parameters())
    if not video_only:
        params += list(fuse.parameters())
    opt = torch.optim.Adam(params, lr=cfg["learning_rate"])

    start_epoch = 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device)
        cnn.load_state_dict(ck["cnn"]); rnn.load_state_dict(ck["rnn"]); fuse.load_state_dict(ck["fuse"])
        opt.load_state_dict(ck["opt"])
        np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu() if torch.is_tensor(ck["torch_rng"]) else ck["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() if torch.is_tensor(s) else s for s in ck["cuda_rng"]])
        start_epoch = ck["epoch"] + 1
        print(f"[{held}/{args.arm}] RESUME at epoch {start_epoch+1}/{args.epochs}", flush=True)

    def save_ckpt(ep: int) -> None:
        torch.save({
            "epoch": ep,
            "cnn": cnn.state_dict(), "rnn": rnn.state_dict(), "fuse": fuse.state_dict(),
            "opt": opt.state_dict(),
            "np_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        }, ckpt_path)

    print(f"[{held}/{args.arm}] n_train={len(train_f)} n_valid={len(valid_f)} start_epoch={start_epoch+1}", flush=True)
    for ep in range(start_epoch, args.epochs):
        # Fresh iterator each epoch draws the shuffle from the global torch RNG, exactly
        # as the monolithic run does. Epoch-boundary checkpoint therefore reproduces the
        # uninterrupted trajectory bit-for-bit.
        it = iter(train_loader)
        nb = len(train_loader)
        for bi, (x, y, p) in enumerate(it):
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True); p = p.to(device, non_blocking=True)
            opt.zero_grad()
            feat = rnn.forward_feat(cnn(x))
            out = rnn.fc2(feat) if video_only else fuse(feat, p)
            loss = torch.nn.functional.cross_entropy(out, y)
            loss.backward()
            opt.step()
            if bi % 200 == 0:
                rss = _rss_mb()
                print(f"[{held}/{args.arm}] ep{ep+1} b{bi}/{nb} loss={loss.item():.3f} rss={rss:.0f}MB", flush=True)
        print(f"[{held}/{args.arm}] epoch {ep+1}/{args.epochs} complete rss={_rss_mb():.0f}MB", flush=True)
        save_ckpt(ep)

    metrics = T.eval_epoch(cnn, rnn, fuse, device, valid_loader, video_only)
    acc = metrics["acc"]
    delta_pp = (acc - maj["majority_acc"]) * 100.0
    rec = {
        "held_out_camera": held,
        "valid_acc": acc,
        "balanced_acc": metrics["balanced_acc"],
        "macro_f1": metrics["macro_f1"],
        "n_valid": len(valid_f),
        "n_train": len(train_f),
        "video_only": video_only,
        "epochs": args.epochs,
        "seed": args.seed,
        "majority_acc": maj["majority_acc"],
        "majority_class": maj.get("majority_class_name"),
        "class_counts": maj.get("class_counts"),
        "delta_vs_majority_pp": delta_pp,
        "phys_standardize": "train_fold_only",
        "phys_impute": "train_fold_median",
    }
    with NDJSON.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    if ckpt_path.exists():
        ckpt_path.unlink()
    print(f"[{held}/{args.arm}] DONE valid_acc={acc:.4f} bal={metrics['balanced_acc']:.4f} "
          f"maj={maj['majority_acc']:.4f} delta_pp={delta_pp:+.1f}", flush=True)


if __name__ == "__main__":
    main()
