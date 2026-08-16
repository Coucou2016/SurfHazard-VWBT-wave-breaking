"""Physics-fusion LOCO CRNN: video + Hs/Tp/tide/尉.

Does not overwrite outputs/locked_results_v1/ or leave_one_site_out/losoo_metrics.json.
Writes outputs/innovation/physics_loco_*.json

Usage:
  # wiring smoke (1 camera, tiny subset, 1 epoch)
  python scripts/models/train_crnn_physics_loco.py --smoke

  # full LOCO (needs CUDA torch)
  python scripts/models/train_crnn_physics_loco.py --epochs 5 --held-out horace
  python scripts/models/train_crnn_physics_loco.py --epochs 20
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))
from crnn_model import DecoderRNN, ResCNNEncoder, build_transform  # noqa: E402
from project_paths import resolve_project_root  # noqa: E402
from train_crnn_losoo import camera_to_group, infer_camera  # noqa: E402

PHYS_KEYS = ["hs", "tp", "eta_m", "tide_phase", "xi0_camera", "obliquity_deg"]
CLASS_NAMES = ("Plunging", "Spilling", "Surging")  # LabelEncoder order in config.yaml


class PhysicsFusionHead(nn.Module):
    """RNN class logits fused with a small MLP on standardized physics."""

    def __init__(self, n_phys=6, h_fc=256, n_classes=3, drop_p=0.3):
        super().__init__()
        self.phys = nn.Sequential(
            nn.Linear(n_phys, 64),
            nn.ReLU(),
            nn.Dropout(drop_p),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.head = nn.Linear(h_fc + 32, n_classes)

    def forward(self, rnn_feat: torch.Tensor, x_phys: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([rnn_feat, self.phys(x_phys)], dim=1))


class DecoderRNNFeat(DecoderRNN):
    """Same LSTM as DecoderRNN but returns pre-logit features."""

    def forward_feat(self, x_rnn):
        self.lstm.flatten_parameters()
        rnn_out, _ = self.lstm(x_rnn, None)
        x = self.fc1(rnn_out[:, -1, :])
        x = F.relu(x)
        x = F.dropout(x, p=self.drop_p, training=self.training)
        return x

    def forward(self, x_rnn):
        return self.fc2(self.forward_feat(x_rnn))


class DatasetCRNNPhys(Dataset):
    def __init__(self, data_path, folders, labels, frames, phys_map, transform=None):
        self.data_path = data_path
        self.folders = folders
        self.labels = labels
        self.frames = frames
        self.phys_map = phys_map
        self.transform = transform
        self.zero = np.zeros(len(PHYS_KEYS), dtype=np.float32)

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, index):
        folder = self.folders[index]
        images = []
        for i in self.frames:
            image = Image.open(os.path.join(self.data_path, folder, f"frame_{i:06d}.jpg"))
            if self.transform is not None:
                image = self.transform(image)
            images.append(image)
        x = torch.stack(images, dim=0)
        y = torch.tensor(self.labels[index], dtype=torch.long)
        p = self.phys_map.get(folder, self.zero)
        return x, y, torch.from_numpy(np.asarray(p, dtype=np.float32))


def load_phys_raw(path: Path) -> dict[str, np.ndarray]:
    """Load raw physics vectors; keep NaNs so train-fold imputation can be applied later."""
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    ids, mat = [], []
    for r in rows:
        ids.append(r["clip_id"])
        row = []
        for k in PHYS_KEYS:
            try:
                row.append(float(r.get(k) or "nan"))
            except ValueError:
                row.append(float("nan"))
        mat.append(row)
    arr = np.asarray(mat, dtype=np.float32)
    return {i: arr[n] for n, i in enumerate(ids)}


def standardize_phys_map(
    phys_raw: dict[str, np.ndarray], train_folders: list[str]
) -> dict[str, np.ndarray]:
    """Impute + z-score using TRAIN fold only (avoid LOCO leakage into held-out camera)."""
    train_mat = np.stack(
        [phys_raw.get(f, np.full(len(PHYS_KEYS), np.nan, dtype=np.float32)) for f in train_folders],
        axis=0,
    )
    med = np.nanmedian(train_mat, axis=0)
    for j in range(train_mat.shape[1]):
        fill = med[j] if np.isfinite(med[j]) else 0.0
        col = train_mat[:, j]
        col[np.isnan(col)] = fill
        train_mat[:, j] = col
    mu = train_mat.mean(0)
    sd = train_mat.std(0)
    sd[sd < 1e-8] = 1.0
    out: dict[str, np.ndarray] = {}
    for cid, vec in phys_raw.items():
        v = np.asarray(vec, dtype=np.float32).copy()
        for j in range(len(PHYS_KEYS)):
            if not np.isfinite(v[j]):
                v[j] = med[j] if np.isfinite(med[j]) else 0.0
        out[cid] = ((v - mu) / sd).astype(np.float32)
    return out


def majority_baseline(labels: list[int]) -> dict:
    """Held-out majority-class accuracy and class prior (fair LOCO compare)."""
    y = np.asarray(labels, dtype=int)
    if len(y) == 0:
        return {"majority_acc": float("nan"), "majority_class": None, "class_counts": {}}
    counts = {int(c): int((y == c).sum()) for c in sorted(set(y.tolist()))}
    maj_c = max(counts, key=counts.get)
    return {
        "majority_acc": float(counts[maj_c] / len(y)),
        "majority_class": int(maj_c),
        "majority_class_name": CLASS_NAMES[maj_c] if 0 <= maj_c < len(CLASS_NAMES) else str(maj_c),
        "class_counts": counts,
        "n": int(len(y)),
    }


def make_loader(data_path, folders, labels, frames, phys, transform, batch_size, shuffle, device, drop_last):
    ds = DatasetCRNNPhys(data_path, folders, labels, frames, phys, transform)
    kw = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": 0, "drop_last": drop_last}
    if device.type == "cuda":
        kw["pin_memory"] = True
    return DataLoader(ds, **kw)


def train_epoch(cnn, rnn, fuse, device, loader, optimizer, video_only: bool):
    cnn.train()
    rnn.train()
    fuse.train()
    losses, scores = [], []
    n_batches = len(loader)
    log_every = max(1, n_batches // 10)
    for bi, (x, y, p) in enumerate(loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        p = p.to(device, non_blocking=True)
        optimizer.zero_grad()
        feat = rnn.forward_feat(cnn(x))
        out = rnn.fc2(feat) if video_only else fuse(feat, p)
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        pred = torch.max(out, 1)[1]
        scores.append(accuracy_score(y.cpu().numpy(), pred.cpu().numpy()))
        losses.append(loss.item())
        if bi == 1 or bi % log_every == 0 or bi == n_batches:
            print(
                f"    batch {bi}/{n_batches} loss={losses[-1]:.3f} acc={scores[-1]:.3f}",
                flush=True,
            )
    return float(np.mean(losses)), float(np.mean(scores))


@torch.no_grad()
def eval_epoch(cnn, rnn, fuse, device, loader, video_only: bool):
    cnn.eval()
    rnn.eval()
    fuse.eval()
    y_true, y_pred = [], []
    for x, y, p in loader:
        x, y, p = x.to(device), y.to(device), p.to(device)
        feat = rnn.forward_feat(cnn(x))
        out = rnn.fc2(feat) if video_only else fuse(feat, p)
        pred = torch.max(out, 1)[1]
        y_true.extend(y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    return {
        "acc": float(accuracy_score(yt, yp)),
        "balanced_acc": float(balanced_accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0)),
    }


def run_one(held, by_camera, data_path, frames, transform, phys_raw, cfg, device, epochs, video_only, smoke):
    train_f, train_y, valid_f, valid_y = [], [], [], []
    for cam, (ff, yy) in by_camera.items():
        if cam == held:
            valid_f, valid_y = list(ff), list(yy)
        else:
            train_f.extend(ff)
            train_y.extend(yy)
    if smoke:
        train_f, train_y = train_f[:64], train_y[:64]
        valid_f, valid_y = valid_f[:32], valid_y[:32]
    if len(valid_f) < 5 or len(train_f) < 10:
        return None
    # Fit z-score on train fold only (held-out camera never enters mu/sd)
    phys = standardize_phys_map(phys_raw, train_f)
    maj = majority_baseline(valid_y)
    print(f"  [{held}] n_train={len(train_f)} n_valid={len(valid_f)} building loaders...", flush=True)
    train_loader = make_loader(str(data_path), train_f, train_y, frames, phys, transform, cfg["batch_size"], True, device, True)
    valid_loader = make_loader(str(data_path), valid_f, valid_y, frames, phys, transform, cfg["batch_size"], False, device, False)
    print(f"  [{held}] loaders ready batches_train={len(train_loader)} building CNN/RNN on {device}...", flush=True)
    cnn = ResCNNEncoder(1024, 768, 0.3, 512).to(device)
    rnn = DecoderRNNFeat(512, 3, 512, 256, 0.3, cfg["num_classes"]).to(device)
    fuse = PhysicsFusionHead(len(PHYS_KEYS), 256, cfg["num_classes"], 0.3).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  [{held}] models ready; starting epochs...", flush=True)
    params = list(cnn.fc1.parameters()) + list(cnn.bn1.parameters())
    params += list(cnn.fc2.parameters()) + list(cnn.bn2.parameters())
    params += list(cnn.fc3.parameters()) + list(rnn.parameters())
    if not video_only:
        params += list(fuse.parameters())
    opt = optim.Adam(params, lr=cfg["learning_rate"])
    for ep in range(epochs):
        tr_loss, tr_acc = train_epoch(cnn, rnn, fuse, device, train_loader, opt, video_only)
        print(f"  [{held}] epoch {ep+1}/{epochs} train_loss={tr_loss:.3f} train_acc={tr_acc:.3f}", flush=True)
    metrics = eval_epoch(cnn, rnn, fuse, device, valid_loader, video_only)
    acc = metrics["acc"]
    delta_pp = (acc - maj["majority_acc"]) * 100.0
    print(
        f"  [{held}] valid_acc={acc:.4f} bal={metrics['balanced_acc']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} majority={maj['majority_acc']:.4f} "
        f"({maj.get('majority_class_name')}) delta_pp={delta_pp:+.1f}",
        flush=True,
    )
    return {
        "held_out_camera": held,
        "valid_acc": acc,
        "balanced_acc": metrics["balanced_acc"],
        "macro_f1": metrics["macro_f1"],
        "n_valid": len(valid_f),
        "n_train": len(train_f),
        "video_only": video_only,
        "epochs": epochs,
        "smoke": smoke,
        "majority_acc": maj["majority_acc"],
        "majority_class": maj.get("majority_class_name"),
        "class_counts": maj.get("class_counts"),
        "delta_vs_majority_pp": delta_pp,
        "phys_standardize": "train_fold_only",
        "phys_impute": "train_fold_median",
    }


def load_index_from_csv(meta_csv: Path, data_path: Path, classes: list[str], check_exists: bool = False):
    """Prefer metadata CSV over os.listdir (junction trees are slow on Windows)."""
    from sklearn.preprocessing import LabelEncoder
    folders, labels = [], []
    missing = 0
    with meta_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r.get("clip_id") or ""
            bt = r.get("breaking_type") or ""
            if bt not in classes:
                continue
            if check_exists and not (data_path / cid / "frame_000001.jpg").exists():
                missing += 1
                continue
            folders.append(cid)
            labels.append(bt)
    le = LabelEncoder()
    le.fit(classes)
    y = le.transform(labels).tolist()
    return folders, y, le, missing


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("config.yaml"))
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--held-out", type=str, default="", help="Single camera group, else all")
    p.add_argument("--video-only", action="store_true", help="Ablation without physics head")
    p.add_argument("--compare", action="store_true", help="Run video-only then fusion on same held-out")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    args = p.parse_args()

    # Unbuffered progress for long LOCO runs
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = resolve_project_root(cfg, args.config)
    out_dir = root / "outputs" / "innovation"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = root / cfg["set_b_flat"]
    print(f"Loading physics covariates (raw; z-score per train fold)...", flush=True)
    phys_raw = load_phys_raw(root / "outputs/innovation/clip_physics_covariates.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device={device} phys_clips={len(phys_raw)}", flush=True)
    if device.type != "cuda" and not args.smoke:
        status = {
            "status": "blocked_no_cuda",
            "torch": torch.__version__,
            "hint": "Use an env with CUDA torch (e.g. force-prompting) or pass --smoke on CPU.",
        }
        (out_dir / "physics_loco_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(status, flush=True)
        return

    meta = root / "data/vwbt/vwbt_master_metadata.csv"
    print(f"Indexing clips via {meta.name} (skip slow junction listdir)...", flush=True)
    folders, labels, _le, missing = load_index_from_csv(meta, data_path, cfg["classes"], check_exists=False)
    print(f"Indexed {len(folders)} clips (exists_checked=False, missing={missing})", flush=True)
    by_camera: dict[str, list] = {}
    for f, y in zip(folders, labels):
        cam = camera_to_group(infer_camera(f))
        by_camera.setdefault(cam, ([], []))
        by_camera[cam][0].append(f)
        by_camera[cam][1].append(y)
    cameras = sorted(by_camera)
    print(f"Cameras: { {c: len(by_camera[c][0]) for c in cameras} }", flush=True)
    if args.held_out:
        cameras = [c for c in cameras if c == args.held_out]
        if not cameras:
            raise SystemExit(f"Unknown held-out {args.held_out}; have {sorted(by_camera)}")
    if args.smoke:
        cameras = cameras[:1]
        args.epochs = min(args.epochs, 1)

    frames = list(range(cfg["begin_frame"], cfg["end_frame"] + 1, cfg["skip_frame"]))
    transform = build_transform(cfg["res_size"])
    results = []
    for held in cameras:
        modes = [True, False] if args.compare else [args.video_only]
        for vo in modes:
            tag = "video_only" if vo else "fusion"
            print(f"=== {held} {tag} epochs={args.epochs} ===", flush=True)
            rec = run_one(held, by_camera, data_path, frames, transform, phys_raw, cfg, device, args.epochs, vo, args.smoke)
            if rec:
                results.append(rec)
                print(
                    f"  -> acc={rec['valid_acc']:.4f} maj={rec['majority_acc']:.4f} "
                    f"delta_pp={rec['delta_vs_majority_pp']:+.1f}",
                    flush=True,
                )

    out_name = "physics_loco_smoke.json" if args.smoke else "physics_loco_metrics.json"
    if args.held_out and not args.smoke:
        out_name = f"physics_loco_{args.held_out}.json"
    # Summarize mean fusion / video-only when present
    fusion_accs = [r["valid_acc"] for r in results if not r.get("video_only")]
    video_accs = [r["valid_acc"] for r in results if r.get("video_only")]
    payload = {
        "device": str(device),
        "phys_keys": PHYS_KEYS,
        "epochs": args.epochs,
        "seed": args.seed,
        "phys_standardize": "train_fold_only",
        "phys_impute": "train_fold_median",
        "locked_video_loco_mean": 0.5421,
        "locked_horace": 0.2804,
        "mean_fusion_acc": float(np.mean(fusion_accs)) if fusion_accs else None,
        "mean_video_only_acc": float(np.mean(video_accs)) if video_accs else None,
        "results": results,
        "note": "Does not overwrite outputs/locked_results_v1/ or losoo_metrics.json. "
        "physics_loco_horace.json (2026-08-15) used global z-score and is exploratory only.",
    }
    (out_dir / out_name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "physics_loco_status.json").write_text(json.dumps({
        "status": "partial" if args.held_out or args.smoke else "done",
        "output": out_name,
        "n_results": len(results),
    }, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir / out_name}", flush=True)


if __name__ == "__main__":
    main()
