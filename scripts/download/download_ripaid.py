"""Download RipAID from Zenodo."""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

ZENODO_RECORD = 15082427
EXPECTED_BYTES = {
    "RipAID_v1.0.0.zip": 6447577925,
    "README_RipAID_v1.0.0.pdf": 2579613,
}
FILES = {
    "RipAID_v1.0.0.zip": f"https://zenodo.org/records/{ZENODO_RECORD}/files/RipAID_v1.0.0.zip",
    "README_RipAID_v1.0.0.pdf": f"https://zenodo.org/records/{ZENODO_RECORD}/files/README_RipAID_v1.0.0.pdf",
}


def download(url: str, dest: Path, expected: int | None = None, chunk: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    if expected and existing >= expected:
        print(f"Skip (complete): {dest.name}")
        return
    headers = {"User-Agent": "surfhazard-ripaid/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        mode = "ab" if existing and resp.status == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = expected or (int(resp.headers.get("Content-Length", 0)) + existing)
        downloaded = existing
        with open(dest, mode) as f:
            while True:
                data = resp.read(chunk)
                if not data:
                    break
                f.write(data)
                downloaded += len(data)
                if total:
                    pct = 100 * downloaded / total
                    print(f"\r  {dest.name}: {downloaded/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%)", end="")
        print()
    final = dest.stat().st_size
    if expected and final < expected:
        raise OSError(f"Incomplete download: {final} bytes, expected {expected}")
    print(f"Downloaded {dest.name} ({final/1e9:.2f} GB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ripaid"))
    parser.add_argument("--readme-only", action="store_true")
    args = parser.parse_args()

    items = {"README_RipAID_v1.0.0.pdf": FILES["README_RipAID_v1.0.0.pdf"]} if args.readme_only else FILES
    for name, url in items.items():
        dest = args.output_dir / name
        expected = EXPECTED_BYTES.get(name)
        if dest.exists() and expected and dest.stat().st_size >= expected:
            print(f"Skip (complete): {name}")
            continue
        print(f"Downloading {name}...")
        download(url, dest, expected=expected)


if __name__ == "__main__":
    main()
