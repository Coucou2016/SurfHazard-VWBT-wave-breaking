"""Download VWBT-9000 files from Figshare with resume support."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

FIGSHARE_ARTICLE_ID = 28814993
API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"

# From Figshare folder_structure field (article 28814993)
SET_B_SITE_IDS = {
    "A": 56200283, "B": 56200286, "C": 56200244,
    "D": 56200238, "E": 56200235, "F": 56200310,
}
SET_A_SITE_IDS = {
    "A": 56200316, "B": 56200313, "C": 56200289,
    "D": 56200247, "E": 56200241, "F": 56200553,
}
SPECIAL_IDS = {
    "ERA5": 56176808,
    "Set_B_full": 56199587,
    "Set_A_full": 56199590,
}


def fetch_article() -> dict:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "surfhazard-vwbt/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def download_file(file_id: int, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    url = f"https://ndownloader.figshare.com/files/{file_id}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0
    headers = {"User-Agent": "surfhazard-vwbt/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=300) as resp:
        mode = "ab" if existing and resp.status == 206 else "wb"
        if mode == "wb":
            existing = 0
        total = int(resp.headers.get("Content-Length", 0)) + existing
        downloaded = existing
        with open(dest, mode) as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    print(f"\r  {dest.name}: {downloaded/1e9:.2f}/{total/1e9:.2f} GB ({pct:.1f}%)", end="")
        print()


def match_files(files: list[dict], pattern: str) -> list[dict]:
    rx = re.compile(pattern, re.I)
    return [f for f in files if rx.search(f["name"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/vwbt/raw"))
    parser.add_argument("--pattern", default="Set_B_by_site", help="Regex to filter filenames")
    parser.add_argument("--sites", nargs="*", default=None, help="Site letters e.g. A B C")
    parser.add_argument("--all-set-b", action="store_true", help="Download all Set_B site zips A-F")
    parser.add_argument("--set-a-sites", nargs="*", default=None, help="Download Set_A for sites e.g. E F")
    parser.add_argument("--set-b-sites", nargs="*", default=None, help="Download Set_B for specific sites")
    parser.add_argument("--era5", action="store_true", help="Download ERA5 CSV")
    parser.add_argument("--set-b-full", action="store_true", help="Download full Set_B.zip (~3 GB)")
    parser.add_argument("--set-a-full", action="store_true", help="Download full Set_A.zip (~5 GB)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    article = fetch_article()
    files = article.get("files", [])
    to_download: list[dict] = []

    id_to_file = {f["id"]: f for f in files}

    def by_ids(mapping: dict[str, int], prefix: str) -> None:
        for site, fid in mapping.items():
            if fid in id_to_file:
                f = id_to_file[fid].copy()
                f["name"] = f"{prefix}_site_{site}.zip"
                to_download.append(f)

    if args.all_set_b:
        by_ids(SET_B_SITE_IDS, "Set_B")
    elif args.set_b_sites:
        by_ids({s.upper(): SET_B_SITE_IDS[s.upper()] for s in args.set_b_sites if s.upper() in SET_B_SITE_IDS}, "Set_B")
    elif args.sites:
        by_ids({s.upper(): SET_B_SITE_IDS[s.upper()] for s in args.sites if s.upper() in SET_B_SITE_IDS}, "Set_B")
    elif args.set_a_sites:
        by_ids({s.upper(): SET_A_SITE_IDS[s.upper()] for s in args.set_a_sites if s.upper() in SET_A_SITE_IDS}, "Set_A")
    elif args.era5:
        to_download.append(id_to_file[SPECIAL_IDS["ERA5"]])
    elif args.set_b_full:
        to_download.append(id_to_file[SPECIAL_IDS["Set_B_full"]])
    elif args.set_a_full:
        to_download.append(id_to_file[SPECIAL_IDS["Set_A_full"]])
    else:
        to_download.extend(match_files(files, args.pattern))

    if not to_download:
        print("No files matched. Available files:")
        for f in files:
            print(f"  {f['name']}")
        sys.exit(1)

    total_gb = sum(f.get("size", 0) for f in to_download) / 1e9
    print(f"Matched {len(to_download)} file(s), total ~{total_gb:.2f} GB")
    for f in to_download:
        print(f"  {f['name']}: {f.get('size', 0)/1e9:.2f} GB")

    if args.dry_run:
        return

    for f in to_download:
        dest = args.output_dir / f["name"]
        if dest.exists() and dest.stat().st_size >= f.get("size", 0):
            print(f"Skip (complete): {dest.name}")
            continue
        print(f"Downloading {f['name']} -> {dest}")
        download_file(f["id"], dest)


if __name__ == "__main__":
    main()
