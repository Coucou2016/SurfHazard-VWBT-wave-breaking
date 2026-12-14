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
import zlib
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


def cap_fold_lists(
    folders: list[str], labels: list[int], max_n: int | None, rng: np.random.Generator
) -> tuple[list[str], list[int]]:
    """Cap train/valid without class-sorted CSV prefix collapse.

    Metadata is ordered Plunging→Spilling→Surging, so naive ``[:max_n]`` made
    many held-out valids 100% Plunging and many trains oakisland-only. Prefer
    stratified subsample; fall back to shuffle+prefix if a class is too small.
    """
    if not max_n or max_n <= 0 or len(folders) <= max_n:
        return list(folders), list(labels)
    y = np.asarray(labels, dtype=int)
    idx_by_c = {int(c): np.flatnonzero(y == c) for c in sorted(set(y.tolist()))}
    # Proportional quota; guarantee >=1 from every class that has samples when max_n allows.
    n_cls = len(idx_by_c)
    if n_cls == 0:
        return list(folders), list(labels)
    quotas: dict[int, int] = {}
    remaining = int(max_n)
    for i, (c, ix) in enumerate(idx_by_c.items()):
        if i == n_cls - 1:
            q = remaining
        else:
            q = int(round(max_n * (len(ix) / len(y))))
            q = max(1, min(len(ix), q))
            remaining -= q
        quotas[c] = max(0, min(len(ix), q))
    # Fix last-class overflow/underflow
    total_q = sum(quotas.values())
    last_c = list(idx_by_c.keys())[-1]
    if total_q != max_n:
        quotas[last_c] = max(0, min(len(idx_by_c[last_c]), quotas[last_c] + (max_n - total_q)))
    chosen: list[int] = []
    for c, ix in idx_by_c.items():
        q = quotas.get(c, 0)
        if q <= 0:
            continue
        pick = rng.choice(ix, size=q, replace=False)
        chosen.extend(int(i) for i in pick.tolist())
    if len(chosen) < max_n:
        # Fill remainder uniformly from leftover indices
        leftover = [i for i in range(len(y)) if i not in set(chosen)]
        need = max_n - len(chosen)
        if leftover and need > 0:
            extra = rng.choice(leftover, size=min(need, len(leftover)), replace=False)
            chosen.extend(int(i) for i in np.atleast_1d(extra).tolist())
    rng.shuffle(chosen)
    chosen = chosen[:max_n]
    return [folders[i] for i in chosen], [labels[i] for i in chosen]


def make_loader(data_path, folders, labels, frames, phys, transform, batch_size, shuffle, device, drop_last):
    ds = DatasetCRNNPhys(data_path, folders, labels, frames, phys, transform)
    kw = {"batch_size": batch_size, "shuffle": shuffle, "num_workers": 0, "drop_last": drop_last}
    if device.type == "cuda":
        kw["pin_memory"] = True
    return DataLoader(ds, **kw)


def train_epoch(
    cnn,
    rnn,
    fuse,
    device,
    loader,
    optimizer,
    video_only: bool,
    *,
    steps_done: int = 0,
    steps_target: int | None = None,
    ckpt_every: int = 0,
    ckpt_fn=None,
    ep: int = 0,
):
    """Train one epoch; supports mid-epoch resume via steps_done/steps_target.

    On resume after a host kill, weights already reflect prior steps; we run the
    remaining optimizer steps on a fresh loader shuffle (acceptable for LOCO).
    """
    cnn.train()
    rnn.train()
    fuse.train()
    losses, scores = [], []
    n_batches = len(loader)
    target = int(steps_target) if steps_target is not None else n_batches
    remaining = max(0, target - int(steps_done))
    log_every = max(1, target // 10)
    bi = int(steps_done)
    for x, y, p in loader:
        if remaining <= 0:
            break
        bi += 1
        remaining -= 1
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
        if bi == 1 or bi % log_every == 0 or bi >= target:
            print(
                f"    batch {bi}/{target} loss={losses[-1]:.3f} acc={scores[-1]:.3f}",
                flush=True,
            )
        if ckpt_every and ckpt_fn and bi % ckpt_every == 0 and bi < target:
            ckpt_fn(ep=ep, steps_done=bi, losses=losses, scores=scores)
    if ckpt_fn:
        ckpt_fn(ep=ep, steps_done=bi, losses=losses, scores=scores, epoch_done=True)
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    mean_acc = float(np.mean(scores)) if scores else float("nan")
    return mean_loss, mean_acc, bi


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


def _arm_tag(video_only: bool) -> str:
    return "video_only" if video_only else "fusion"


def _ckpt_path(ckpt_dir: Path, held: str, video_only: bool) -> Path:
    return ckpt_dir / f"ckpt_{held}_{_arm_tag(video_only)}.pt"


def save_arm_ckpt(
    path: Path,
    *,
    cnn,
    rnn,
    fuse,
    opt,
    held: str,
    video_only: bool,
    ep: int,
    steps_done: int,
    epochs: int,
    steps_target: int,
    seed: int,
    n_train: int,
    n_valid: int,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "held_out_camera": held,
        "video_only": video_only,
        "ep": ep,
        "steps_done": steps_done,
        "epochs": epochs,
        "steps_target": steps_target,
        "seed": seed,
        "n_train": n_train,
        "n_valid": n_valid,
        "cnn": cnn.state_dict(),
        "rnn": rnn.state_dict(),
        "fuse": fuse.state_dict(),
        "opt": opt.state_dict(),
        "extra": extra or {},
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    print(f"  ckpt saved {path.name} ep={ep} steps={steps_done}/{steps_target}", flush=True)


def run_one(
    held,
    by_camera,
    data_path,
    frames,
    transform,
    phys_raw,
    cfg,
    device,
    epochs,
    video_only,
    smoke,
    *,
    ckpt_dir: Path | None = None,
    ckpt_every: int = 64,
    seed: int = 42,
    resume: bool = True,
):
    train_f, train_y, valid_f, valid_y = [], [], [], []
    for cam, (ff, yy) in by_camera.items():
        if cam == held:
            valid_f, valid_y = list(ff), list(yy)
        else:
            train_f.extend(ff)
            train_y.extend(yy)
    # Deterministic per-fold RNG so caps are reproducible but not CSV-prefix biased.
    rng = np.random.default_rng(int(seed) + (zlib.crc32(held.encode("utf-8")) & 0xFFFFFFFF))
    if smoke:
        train_f, train_y = cap_fold_lists(train_f, train_y, 64, rng)
        valid_f, valid_y = cap_fold_lists(valid_f, valid_y, 32, rng)
    if cfg.get("max_train"):
        train_f, train_y = cap_fold_lists(train_f, train_y, int(cfg["max_train"]), rng)
    if cfg.get("max_valid"):
        valid_f, valid_y = cap_fold_lists(valid_f, valid_y, int(cfg["max_valid"]), rng)
    if len(valid_f) < 5 or len(train_f) < 10:
        return None
    # Fit z-score on train fold only (held-out camera never enters mu/sd)
    phys = standardize_phys_map(phys_raw, train_f)
    maj = majority_baseline(valid_y)
    train_counts = majority_baseline(train_y).get("class_counts", {})
    def _fmt_counts(d: dict) -> str:
        return "/".join(str(int(d.get(i, 0))) for i in range(len(CLASS_NAMES)))
    print(
        f"  [{held}] n_train={len(train_f)} n_valid={len(valid_f)} "
        f"train_P/Sp/Su={_fmt_counts(train_counts)} "
        f"valid_P/Sp/Su={_fmt_counts(maj.get('class_counts') or {})} "
        f"maj={maj['majority_acc']:.3f} building loaders...",
        flush=True,
    )
    train_loader = make_loader(str(data_path), train_f, train_y, frames, phys, transform, cfg["batch_size"], True, device, True)
    valid_loader = make_loader(str(data_path), valid_f, valid_y, frames, phys, transform, cfg["batch_size"], False, device, False)
    steps_target = len(train_loader)
    print(f"  [{held}] loaders ready batches_train={steps_target} building CNN/RNN on {device}...", flush=True)
    cnn = ResCNNEncoder(1024, 768, 0.3, 512).to(device)
    rnn = DecoderRNNFeat(512, 3, 512, 256, 0.3, cfg["num_classes"]).to(device)
    fuse = PhysicsFusionHead(len(PHYS_KEYS), 256, cfg["num_classes"], 0.3).to(device)
    params = list(cnn.fc1.parameters()) + list(cnn.bn1.parameters())
    params += list(cnn.fc2.parameters()) + list(cnn.bn2.parameters())
    params += list(cnn.fc3.parameters()) + list(rnn.parameters())
    if not video_only:
        params += list(fuse.parameters())
    opt = optim.Adam(params, lr=cfg["learning_rate"])

    start_ep = 0
    start_steps = 0
    ckpt_file = _ckpt_path(ckpt_dir, held, video_only) if ckpt_dir else None
    if resume and ckpt_file and ckpt_file.exists():
        try:
            try:
                blob = torch.load(ckpt_file, map_location=device, weights_only=False)
            except TypeError:
                blob = torch.load(ckpt_file, map_location=device)
            if (
                blob.get("held_out_camera") == held
                and bool(blob.get("video_only")) == bool(video_only)
                and int(blob.get("epochs", -1)) == int(epochs)
                and int(blob.get("n_train", -1)) == len(train_f)
            ):
                cnn.load_state_dict(blob["cnn"])
                rnn.load_state_dict(blob["rnn"])
                fuse.load_state_dict(blob["fuse"])
                opt.load_state_dict(blob["opt"])
                start_ep = int(blob.get("ep", 0))
                start_steps = int(blob.get("steps_done", 0))
                # If last save marked epoch_done, advance to next epoch.
                if blob.get("extra", {}).get("epoch_done") and start_steps >= int(
                    blob.get("steps_target", steps_target)
                ):
                    start_ep += 1
                    start_steps = 0
                print(
                    f"  [{held}] RESUME {_arm_tag(video_only)} from {ckpt_file.name} "
                    f"ep={start_ep} steps={start_steps}",
                    flush=True,
                )
            else:
                print(f"  [{held}] ckpt mismatch; starting fresh ({ckpt_file.name})", flush=True)
        except Exception as exc:
            print(f"  [{held}] ckpt load failed ({exc}); starting fresh", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"  [{held}] models ready; starting epochs from ep={start_ep}...", flush=True)

    def _ckpt_fn(ep, steps_done, losses=None, scores=None, epoch_done=False):
        if not ckpt_file:
            return
        save_arm_ckpt(
            ckpt_file,
            cnn=cnn,
            rnn=rnn,
            fuse=fuse,
            opt=opt,
            held=held,
            video_only=video_only,
            ep=ep,
            steps_done=steps_done,
            epochs=epochs,
            steps_target=steps_target,
            seed=seed,
            n_train=len(train_f),
            n_valid=len(valid_f),
            extra={"epoch_done": bool(epoch_done), "loss_tail": (losses or [])[-1:] , "acc_tail": (scores or [])[-1:]},
        )

    for ep in range(start_ep, epochs):
        steps0 = start_steps if ep == start_ep else 0
        tr_loss, tr_acc, _bi = train_epoch(
            cnn,
            rnn,
            fuse,
            device,
            train_loader,
            opt,
            video_only,
            steps_done=steps0,
            steps_target=steps_target,
            ckpt_every=ckpt_every if ckpt_file else 0,
            ckpt_fn=_ckpt_fn if ckpt_file else None,
            ep=ep,
        )
        print(f"  [{held}] epoch {ep+1}/{epochs} train_loss={tr_loss:.3f} train_acc={tr_acc:.3f}", flush=True)
        start_steps = 0  # only first resumed epoch uses mid-epoch offset
    metrics = eval_epoch(cnn, rnn, fuse, device, valid_loader, video_only)
    acc = metrics["acc"]
    delta_pp = (acc - maj["majority_acc"]) * 100.0
    print(
        f"  [{held}] valid_acc={acc:.4f} bal={metrics['balanced_acc']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} majority={maj['majority_acc']:.4f} "
        f"({maj.get('majority_class_name')}) delta_pp={delta_pp:+.1f}",
        flush=True,
    )
    if ckpt_file and ckpt_file.exists():
        # Arm finished — remove mid-run weights so a retry does not re-eval stale state.
        try:
            ckpt_file.unlink()
            print(f"  [{held}] cleared ckpt {ckpt_file.name}", flush=True)
        except OSError:
            pass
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
        "train_class_counts": train_counts,
        "delta_vs_majority_pp": delta_pp,
        "phys_standardize": "train_fold_only",
        "phys_impute": "train_fold_median",
        "max_train": int(cfg.get("max_train") or 0),
        "max_valid": int(cfg.get("max_valid") or 0),
        "batch_size": int(cfg.get("batch_size") or 0),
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
    p.add_argument("--skip", type=str, default="", help="Comma-separated camera groups to skip (e.g. done cameras)")
    p.add_argument("--video-only", action="store_true", help="Ablation without physics head")
    p.add_argument("--compare", action="store_true", help="Run video-only then fusion on same held-out")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for reproducibility")
    p.add_argument("--batch-size", type=int, default=0, help="Override config batch_size (0=use config)")
    p.add_argument("--max-train", type=int, default=0, help="Cap train clips per fold (0=all)")
    p.add_argument("--max-valid", type=int, default=0, help="Cap valid clips (0=all)")
    p.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Dir for mid-epoch weight checkpoints (default: outputs/innovation/loco_ckpts)",
    )
    p.add_argument(
        "--ckpt-every",
        type=int,
        default=64,
        help="Save mid-epoch weights every N batches (0=epoch-end only)",
    )
    p.add_argument("--no-resume", action="store_true", help="Ignore existing weight checkpoints")
    p.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional output/ckpt name tag (e.g. surv) to avoid clobbering mini JSON",
    )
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
    if args.batch_size and args.batch_size > 0:
        cfg["batch_size"] = int(args.batch_size)
        print(f"batch_size override={cfg['batch_size']}", flush=True)
    if args.max_train and args.max_train > 0:
        cfg['max_train'] = int(args.max_train)
    if args.max_valid and args.max_valid > 0:
        cfg['max_valid'] = int(args.max_valid)
    root = resolve_project_root(cfg, args.config)
    out_dir = root / "outputs" / "innovation"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (args.run_tag or "").strip().replace(" ", "_")
    ckpt_dir = args.ckpt_dir or (out_dir / "loco_ckpts")
    if tag and args.ckpt_dir is None:
        ckpt_dir = ckpt_dir / tag
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    data_path = root / cfg["set_b_flat"]
    print(f"Loading physics covariates (raw; z-score per train fold)...", flush=True)
    phys_raw = load_phys_raw(root / "outputs/innovation/clip_physics_covariates.csv")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Device={device} phys_clips={len(phys_raw)} ckpt_dir={ckpt_dir} "
        f"ckpt_every={args.ckpt_every} resume={not args.no_resume} run_tag={tag or '-'}",
        flush=True,
    )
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
    if args.skip:
        skip = {s.strip() for s in args.skip.split(",") if s.strip()}
        cameras = [c for c in cameras if c not in skip]
        print(f"Skipping done cameras {sorted(skip)}; remaining {cameras}", flush=True)
    if args.smoke:
        cameras = cameras[:1]
        args.epochs = min(args.epochs, 1)

    frames = list(range(cfg["begin_frame"], cfg["end_frame"] + 1, cfg["skip_frame"]))
    transform = build_transform(cfg["res_size"])
    out_name = "physics_loco_smoke.json" if args.smoke else "physics_loco_metrics.json"
    if args.held_out and not args.smoke:
        out_name = f"physics_loco_{tag}_{args.held_out}.json" if tag else f"physics_loco_{args.held_out}.json"
    if args.compare and not args.smoke and not args.held_out:
        out_name = f"physics_loco_{tag}_compare_metrics.json" if tag else "physics_loco_compare_metrics.json"

    def _write_payload(results: list, *, partial: bool = False) -> Path:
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
            "partial": partial,
            "note": "Does not overwrite outputs/locked_results_v1/ or losoo_metrics.json. "
            "physics_loco_horace.json (2026-08-15) used global z-score and is exploratory only.",
        }
        path = out_dir / out_name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "physics_loco_status.json").write_text(json.dumps({
            "status": "partial" if (partial or args.held_out or args.smoke) else "done",
            "output": out_name,
            "n_results": len(results),
        }, indent=2), encoding="utf-8")
        return path

    # Seed results from prior partial JSON so finished arms are not re-run.
    results = []
    out_path_seed = out_dir / out_name
    if out_path_seed.exists() and not args.smoke and not args.no_resume:
        try:
            prior = json.loads(out_path_seed.read_text(encoding="utf-8"))
            results = list(prior.get("results") or [])
            if results:
                print(f"Loaded {len(results)} prior arm result(s) from {out_path_seed.name}", flush=True)
        except Exception as exc:
            print(f"Could not load prior results ({exc}); starting empty", flush=True)

    def _arm_done(held: str, vo: bool) -> bool:
        for r in results:
            if r.get("held_out_camera") != held:
                continue
            if bool(r.get("video_only")) != bool(vo):
                continue
            # Require matching budget so mini JSON cannot poison a survivor resume.
            if int(r.get("epochs", -1)) != int(args.epochs):
                continue
            want_mt = int(cfg.get("max_train") or 0)
            got_mt = int(r.get("max_train") or 0)
            if want_mt and got_mt and want_mt != got_mt:
                continue
            return True
        return False

    for held in cameras:
        modes = [True, False] if args.compare else [args.video_only]
        for vo in modes:
            tag = "video_only" if vo else "fusion"
            if _arm_done(held, vo):
                print(f"=== {held} {tag} SKIP (already in results) ===", flush=True)
                continue
            print(f"=== {held} {tag} epochs={args.epochs} ===", flush=True)
            rec = run_one(
                held,
                by_camera,
                data_path,
                frames,
                transform,
                phys_raw,
                cfg,
                device,
                args.epochs,
                vo,
                args.smoke,
                ckpt_dir=ckpt_dir,
                ckpt_every=int(args.ckpt_every),
                seed=args.seed,
                resume=not args.no_resume,
            )
            if rec:
                results.append(rec)
                print(
                    f"  -> acc={rec['valid_acc']:.4f} maj={rec['majority_acc']:.4f} "
                    f"delta_pp={rec['delta_vs_majority_pp']:+.1f}",
                    flush=True,
                )
                # Checkpoint after each arm so host kills do not discard finished modes.
                wrote = _write_payload(results, partial=True)
                print(f"  checkpoint {wrote.name} n={len(results)}", flush=True)

    wrote = _write_payload(results, partial=False)
    print(f"Wrote {wrote}", flush=True)


if __name__ == "__main__":
    main()
