"""List all files in the VWBT-9000 Figshare collection."""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

FIGSHARE_ARTICLE_ID = 28814993
API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"


def fetch_article() -> dict:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "surfhazard-vwbt/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/vwbt/figshare_files.json"))
    args = parser.parse_args()

    article = fetch_article()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(article, indent=2), encoding="utf-8")

    print(f"Title: {article.get('title')}")
    print(f"DOI: {article.get('doi')}")
    print(f"Files ({len(article.get('files', []))}):")
    for f in article.get("files", []):
        size_gb = f.get("size", 0) / 1e9
        print(f"  {f['name']}: {size_gb:.2f} GB  id={f['id']}")
    print(f"\nSaved metadata to {args.output}")


if __name__ == "__main__":
    main()
