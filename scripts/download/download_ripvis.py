"""Download RipVIS dataset from HuggingFace (supports annotations-only or full)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/ripvis"))
    parser.add_argument("--repo", default="Irikos/RipVIS")
    parser.add_argument(
        "--mode",
        choices=["coco", "annotations", "full"],
        default="coco",
        help="coco=JSON only (~100 MB); annotations=JSON+zips; full=all files",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Installing huggingface_hub...")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "huggingface_hub", "-i", "https://pypi.org/simple/"]
        )
        from huggingface_hub import snapshot_download

    if args.mode == "coco":
        allow = [
            "**/coco_annotations/*.json",
            "README.md",
            "RipVIS*.pdf",
            "*.py",
        ]
        ignore = ["**/*.zip", "**/*.mp4", "**/videos/**"]
    elif args.mode == "annotations":
        allow = [
            "*.json", "*.zip", "*.pdf", "*.md", "*.py",
            "train/coco_annotations/**", "val/coco_annotations/**",
            "test/coco_annotations/**",
        ]
        ignore = ["**/videos/**", "**/*.mp4"]
    else:
        allow = None
        ignore = None

    print(f"Downloading {args.repo} ({args.mode}) -> {args.output_dir}")
    path = snapshot_download(
        repo_id=args.repo,
        repo_type="dataset",
        local_dir=str(args.output_dir),
        allow_patterns=allow,
        ignore_patterns=ignore,
        resume_download=True,
        max_workers=4,
    )
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
