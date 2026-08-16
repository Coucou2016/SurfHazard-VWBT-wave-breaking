"""Minimal CRNN training demo on local VWBT Set_B subset."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from crnn_model import DecoderRNN, ResCNNEncoder, build_transform, make_loader


def parse_label(folder_name: str, classes: list[str]) -> str | None:
    for c in classes:
        if folder_name.startswith(c + "-"):
            return c
    return None


def load_index(data_path: Path, classes: list[str], max_clips: int | None, seed: int):
    folders = []
    labels = []
    for name in sorted(os.listdir(data_path)):
        label = parse_label(name, classes)
        if label:
            folders.append(name)
            labels.append(label)
    pairs = list(zip(folders, labels))
    random.seed(seed)
    random.shuffle(pairs)
    if max_clips and len(pairs) > max_clips:
        pairs = pairs[:max_clips]
    folders, labels = zip(*pairs) if pairs else ([], [])
    le = LabelEncoder()
    le.fit(classes)
    y = le.transform(list(labels)).tolist()
    return list(folders), y, le


def train_epoch(cnn, rnn, device, loader, optimizer):
    cnn.train()
    rnn.train()
    losses, scores = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device).view(-1)
        optimizer.zero_grad()
        out = rnn(cnn(x))
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()
        pred = torch.max(out, 1)[1]
        acc = accuracy_score(
            y.cpu().numpy(), pred.cpu().numpy()
        )
        losses.append(loss.item())
        scores.append(acc)
    return float(np.mean(losses)), float(np.mean(scores))


@torch.no_grad()
def eval_epoch(cnn, rnn, device, loader):
    cnn.eval()
    rnn.eval()
    losses, y_true, y_pred = [], [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device).view(-1)
        out = rnn(cnn(x))
        loss = F.cross_entropy(out, y, reduction="sum")
        losses.append(loss.item() / len(y))
        pred = torch.max(out, 1)[1]
        y_true.extend(y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())
    return float(np.mean(losses)), accuracy_score(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    data_path = root / cfg["set_b_flat"]
    out_dir = root / cfg["train_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    folders, labels, le = load_index(
        data_path,
        cfg["classes"],
        cfg.get("demo_max_clips"),
        seed=42,
    )
    if len(folders) < 6:
        raise SystemExit(f"Need more clips under {data_path}")

    train_f, valid_f, train_y, valid_y = train_test_split(
        folders,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    frames = list(
        range(cfg["begin_frame"], cfg["end_frame"] + 1, cfg["skip_frame"])
    )
    transform = build_transform(cfg["res_size"])
    batch_size = cfg["batch_size"]
    nw = cfg["num_workers"]

    train_loader = make_loader(
        str(data_path),
        train_f,
        train_y,
        frames,
        transform,
        batch_size,
        True,
        nw,
        device,
    )
    valid_loader = make_loader(
        str(data_path),
        valid_f,
        valid_y,
        frames,
        transform,
        batch_size,
        False,
        nw,
        device,
    )

    cnn = ResCNNEncoder(
        fc_hidden1=1024,
        fc_hidden2=768,
        drop_p=0.3,
        CNN_embed_dim=512,
    ).to(device)
    rnn = DecoderRNN(
        CNN_embed_dim=512,
        h_RNN_layers=3,
        h_RNN=512,
        h_FC_dim=256,
        drop_p=0.3,
        num_classes=cfg["num_classes"],
    ).to(device)

    params = list(cnn.fc1.parameters()) + list(cnn.bn1.parameters())
    params += list(cnn.fc2.parameters()) + list(cnn.bn2.parameters())
    params += list(cnn.fc3.parameters()) + list(rnn.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg["learning_rate"])

    history = []
    best_acc = -1.0
    model_dir = out_dir / "models"
    model_dir.mkdir(exist_ok=True)

    for epoch in range(cfg["demo_epochs"]):
        tr_loss, tr_acc = train_epoch(cnn, rnn, device, train_loader, optimizer)
        va_loss, va_acc = eval_epoch(cnn, rnn, device, valid_loader)
        row = {
            "epoch": epoch + 1,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "valid_loss": va_loss,
            "valid_acc": va_acc,
        }
        history.append(row)
        print(
            f"Epoch {epoch+1}/{cfg['demo_epochs']} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.2%} "
            f"valid_loss={va_loss:.4f} valid_acc={va_acc:.2%}"
        )
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(cnn.state_dict(), model_dir / "cnn_encoder.pth")
            torch.save(rnn.state_dict(), model_dir / "rnn_decoder.pth")

    (out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "device": str(device),
                "num_train": len(train_f),
                "num_valid": len(valid_f),
                "classes": cfg["classes"],
                "history": history,
                "best_valid_acc": best_acc,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best validation accuracy: {best_acc:.2%}")
    print(f"Models saved to {model_dir}")
    print(f"Metrics: {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
