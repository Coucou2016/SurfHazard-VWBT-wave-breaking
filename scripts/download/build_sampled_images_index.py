"""Index extracted RipVIS train/sampled_images JPGs (post Expand-Archive)."""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "ripvis" / "train" / "sampled_images"
OUT = ROOT / "data" / "ripvis" / "sampled_images_index.csv"


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing {SRC}")
    jpgs = sorted(SRC.rglob("*.jpg"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rel_path", "file_name", "subdir", "stem"])
        for j in jpgs:
            w.writerow(
                [
                    j.relative_to(SRC).as_posix(),
                    j.name,
                    j.parent.relative_to(SRC).as_posix(),
                    j.stem,
                ]
            )
    prefixes = sorted({"/".join(j.relative_to(SRC).parts[:2]) for j in jpgs if len(j.relative_to(SRC).parts) >= 2})
    print(f"n_jpg={len(jpgs)} wrote={OUT}")
    for p in prefixes[:20]:
        print(f"prefix {p}")


if __name__ == "__main__":
    main()
