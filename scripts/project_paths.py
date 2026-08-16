"""Resolve the repository root without hardcoded drive letters (D:/ vs I:/)."""
from __future__ import annotations

from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    """Walk upward until config.yaml and configs/ are found."""
    p = Path(start or __file__).resolve()
    if p.is_file():
        p = p.parent
    for cand in (p, *p.parents):
        if (cand / "config.yaml").exists() and (cand / "configs").is_dir():
            return cand
    return Path(__file__).resolve().parent.parent


def resolve_project_root(cfg: dict | None = None, config_path: Path | None = None) -> Path:
    """Yaml paths are relative to the repo. Absolute project_root is used only if it exists."""
    root = repo_root(config_path)
    if not cfg:
        return root
    raw = cfg.get("project_root")
    if raw in (None, "", "."):
        return root
    p = Path(str(raw))
    if p.is_absolute():
        return p if p.exists() else root
    return (root / p).resolve()
