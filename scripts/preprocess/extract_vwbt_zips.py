"""Extract downloaded VWBT zip files to data/vwbt/extracted/."""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def extract_zip(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {zip_path.name} -> {out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/vwbt/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/vwbt/extracted"))
    args = parser.parse_args()

    for zp in sorted(args.raw_dir.glob("*.zip")):
        target = args.out_dir / zp.stem
        if target.exists() and any(target.iterdir()):
            print(f"Skip (exists): {zp.name}")
            continue
        try:
            extract_zip(zp, target)
        except zipfile.BadZipFile as e:
            print(f"Bad/incomplete zip {zp.name}: {e}")


if __name__ == "__main__":
    main()
