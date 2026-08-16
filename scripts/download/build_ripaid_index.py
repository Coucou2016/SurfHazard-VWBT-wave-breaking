"""Build ripaid_index.csv from RipAID annotations."""
from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ripaid-dir", type=Path, default=Path("data/ripaid"))
    parser.add_argument("--output", type=Path, default=Path("data/ripaid/ripaid_index.csv"))
    args = parser.parse_args()

    rows = []
    extract_dir = args.ripaid_dir / "extracted"
    zip_path = args.ripaid_dir / "RipAID_v1.0.0.zip"

    if zip_path.exists() and not extract_dir.exists():
        print(f"Extracting {zip_path.name}...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    search_root = extract_dir if extract_dir.exists() else args.ripaid_dir
    for fp in search_root.rglob("*"):
        if fp.suffix.lower() in (".png", ".jpg", ".jpeg"):
            rows.append({"path": str(fp.relative_to(search_root)), "type": "image"})
        elif fp.suffix.lower() == ".json" and "coco" in fp.name.lower():
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                for img in data.get("images", []):
                    rows.append({
                        "path": img.get("file_name", ""),
                        "type": "annotated",
                        "id": img.get("id"),
                        "width": img.get("width"),
                        "height": img.get("height"),
                    })
            except (json.JSONDecodeError, OSError):
                pass

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with args.output.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"Indexed {len(rows)} entries -> {args.output}")
    else:
        print("RipAID not ready. Run: python scripts/download/download_ripaid.py")


if __name__ == "__main__":
    main()
