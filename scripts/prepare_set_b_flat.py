"""Flatten nested Set_B folders into WB_Set_B_jpg layout for CRNN training."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

FRAME_MARKER = "frame_000001.jpg"


def find_clip_dirs(nested_root: Path) -> list[Path]:
    clips: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(nested_root):
        if FRAME_MARKER in filenames:
            clips.append(Path(dirpath))
            dirnames.clear()
    return clips


def _remove_dst(dst: Path) -> None:
    if dst.is_symlink() or dst.is_file():
        dst.unlink()
        return
    if dst.is_dir():
        try:
            dst.rmdir()
        except OSError:
            shutil.rmtree(dst)


def _link_dir(src: Path, dst: Path) -> None:
    try:
        os.symlink(src, dst, target_is_directory=True)
        return
    except OSError:
        pass
    if os.name == "nt":
        subprocess.check_call(
            ["cmd", "/c", "mklink", "/J", str(dst), str(src)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)


def prepare_flat(nested_roots: list[Path], flat_root: Path, link: bool = True, force: bool = False) -> int:
    flat_root.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    for nested_root in nested_roots:
        if nested_root.exists():
            clips.extend(find_clip_dirs(nested_root))
    created = 0
    for src in clips:
        dst = flat_root / src.name
        if dst.exists():
            if (dst / FRAME_MARKER).exists() and not force:
                continue
            _remove_dst(dst)
        if link:
            _link_dir(src, dst)
        else:
            shutil.copytree(src, dst, dirs_exist_ok=True)
        created += 1
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--copy", action="store_true", help="Copy instead of symlink")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    nested_cfg = cfg.get("set_b_nested", "data/vwbt/extracted")
    nested_paths = nested_cfg if isinstance(nested_cfg, list) else [nested_cfg]
    nested_roots: list[Path] = []
    for rel in nested_paths:
        p = root / rel
        if p.name.startswith("Set_B") or not p.exists():
            nested_roots.append(p)
            continue
        site_dirs = sorted(p.glob("Set_B_site_*")) + sorted(p.glob("Set_B_by_site*"))
        nested_roots.extend(site_dirs or [p])
    flat = root / cfg["set_b_flat"]

    n = prepare_flat(nested_roots, flat, link=not args.copy, force=args.force)
    print(f"Prepared {n} clip folders under {flat}")
    print(f"Sources: {', '.join(str(p) for p in nested_roots)}")


if __name__ == "__main__":
    main()
