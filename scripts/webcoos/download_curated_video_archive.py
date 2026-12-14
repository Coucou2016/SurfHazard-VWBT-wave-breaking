"""Download a small curated WebCOOS video-archive set (3-5 cameras, short windows).

Writes clips under data/webcoos/video_archive_curated/ and an index CSV.
Loads token from accounts/.env via load_tokens (never logs the token).
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "config"))
sys.path.insert(0, str(ROOT / "repos" / "py-webcoos-client"))

from load_tokens import get_webcoos_token  # noqa: E402

# Local-time windows (yyyymmddHHMM). Oak Island 2024-01-15 had 0 clips;
# Hampton Inn VB video-archive inventory starts 2026-02-03 (2024 OOB).
CURATED = [
    {"slug": "hampton_inn_corolla", "match": "Hampton Inn, Corolla", "start": "202401151200", "end": "202401151230"},
    {"slug": "jennette_north", "match": "Jennette's Pier (north", "start": "202401151200", "end": "202401151230"},
    {"slug": "jennette_south", "match": "Jennette's Pier (south", "start": "202401151200", "end": "202401151230"},
    {"slug": "oak_island", "match": "Beachfront (east view), Oak Island", "start": "202411181200", "end": "202411181230"},
    {"slug": "hampton_inn_vb", "match": "Hampton Inn Oceanfront South", "start": "202605151200", "end": "202605151230"},
]


def camera_names(cams) -> list[str]:
    if hasattr(cams, "columns") and "Camera Name" in getattr(cams, "columns", []):
        return list(cams["Camera Name"].values)
    if isinstance(cams, list):
        out = []
        for c in cams:
            if isinstance(c, dict):
                out.append(c.get("name") or c.get("Camera Name") or str(c))
            else:
                out.append(str(c))
        return out
    return [str(cams)]


def pick_camera(cam_list: list[str], match: str) -> str | None:
    for c in cam_list:
        if match.lower() in c.lower():
            return c
    return None


def main() -> None:
    out_root = ROOT / "data" / "webcoos" / "video_archive_curated"
    out_root.mkdir(parents=True, exist_ok=True)
    index_csv = out_root / "webcoos_video_archive_index.csv"
    log_path = ROOT / "outputs" / "webcoos_curated_download_v2.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat()} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    token = get_webcoos_token()
    import pywebcoos

    api = pywebcoos.API(token, verbose=False)
    cam_list = camera_names(api.get_cameras())
    log(f"API OK n_cameras={len(cam_list)}")

    rows: list[dict] = []
    for spec in CURATED:
        name = pick_camera(cam_list, spec["match"])
        if not name:
            log(f"SKIP no match for {spec['match']}")
            rows.append({"slug": spec["slug"], "camera_name": "", "match": spec["match"], "start": spec["start"], "end": spec["end"], "status": "not_found", "error": "", "n_files": 0, "bytes": 0, "save_dir": ""})
            continue
        save_dir = out_root / spec["slug"]
        save_dir.mkdir(parents=True, exist_ok=True)
        status = "ok"
        err = ""
        try:
            log(f"DOWNLOAD {name} {spec['start']}-{spec['end']}")
            api.download(name, "video-archive", spec["start"], spec["end"], interval=1, save_dir=str(save_dir))
        except Exception as e:
            status = "error"
            err = f"{type(e).__name__}: {e}"
            log(f"  FAILED {err}")
        files = [p for p in save_dir.rglob("*") if p.is_file()]
        rows.append({"slug": spec["slug"], "camera_name": name, "match": spec["match"], "start": spec["start"], "end": spec["end"], "status": status, "error": err, "n_files": len(files), "bytes": sum(p.stat().st_size for p in files), "save_dir": str(save_dir.relative_to(ROOT))})
        log(f"  -> status={status} n_files={len(files)}")

    fieldnames = ["slug", "camera_name", "match", "start", "end", "status", "error", "n_files", "bytes", "save_dir"]
    with index_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out_root / "webcoos_video_archive_index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    log(f"Wrote index {index_csv}")


if __name__ == "__main__":
    main()

