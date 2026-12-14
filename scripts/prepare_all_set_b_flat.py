"""Flatten all Set_B_site_* and legacy Set_B_by_site_E under data/vwbt/extracted/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from prepare_set_b_flat import prepare_flat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from project_paths import resolve_project_root
    root = resolve_project_root(cfg, args.config)
    extracted = root / "data/vwbt/extracted"
    flat = root / cfg["set_b_flat"]

    roots = [p for p in sorted(extracted.glob("Set_B*")) if p.is_dir()]
    # prepare_flat expects a list of nested roots
    total = prepare_flat(roots, flat, link=True, force=args.force)
    for nested in roots:
        print(f"source: {nested.name}")
    print(f"Total prepared under {flat}: {total} new links this run")


if __name__ == "__main__":
    main()
