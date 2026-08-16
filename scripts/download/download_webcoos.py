"""WebCOOS sample video download (requires API token)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Cameras to try (from WebCOOS public listings)
SAMPLE_CAMERAS = [
    "Charleston Harbor, SC",
    "Waikiki Sheraton, HI",
    "Duck, NC",
    "Imperial Beach, CA",
    "Boca Raton, FL",
]


def get_token() -> str | None:
    return os.environ.get("WEBCOOS_API_TOKEN") or os.environ.get("WEBCOOS_TOKEN")


def clone_client(dest: Path) -> None:
    if (dest / "py-webcoos-client").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "https://github.com/WebCOOS/py-webcoos-client.git", str(dest / "py-webcoos-client")],
        check=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/webcoos"))
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    clone_client(Path("repos"))

    token = get_token()
    if not token:
        print("WEBCOOS_API_TOKEN not set.")
        print("Register at https://webcoos.org/ -> profile -> API token")
        print("Set: $env:WEBCOOS_API_TOKEN = 'your_token'")
        (args.output_dir / "README_pending_token.txt").write_text(
            "WebCOOS download pending API token.\n"
            "1. Register at https://webcoos.org/\n"
            "2. Get token from profile page\n"
            "3. Set WEBCOOS_API_TOKEN environment variable\n"
            "4. Re-run this script\n",
            encoding="utf-8",
        )
        return

    try:
        import pywebcoos
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pywebcoos"])
        import pywebcoos

    api = pywebcoos.API(token, verbose=True)
    cameras = api.get_cameras()
    cam_list = [c.get("name", c) if isinstance(c, dict) else str(c) for c in cameras]
    (args.output_dir / "camera_list.json").write_text(json.dumps(cam_list, indent=2), encoding="utf-8")
    print(f"Found {len(cam_list)} cameras")

    if args.list_only:
        for c in cam_list[:20]:
            print(f"  {c}")
        return

    for cam in SAMPLE_CAMERAS:
        if cam not in cam_list:
            print(f"Skip (not found): {cam}")
            continue
        save_dir = args.output_dir / cam.replace(",", "").replace(" ", "_")
        save_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(f"Downloading sample from {cam}...")
            api.download(cam, "video-archive", "202401011000", "202401011030", interval=1, save_dir=str(save_dir))
        except Exception as e:
            print(f"  Failed: {e}")


if __name__ == "__main__":
    main()
