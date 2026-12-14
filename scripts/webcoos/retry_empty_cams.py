"""Retry oak_island + hampton_inn_vb with inventory-validated daytime windows."""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "config"))
sys.path.insert(0, str(ROOT / "repos" / "py-webcoos-client"))

from load_tokens import get_webcoos_token  # noqa: E402

SPECS = [
    {
        "slug": "oak_island",
        "name": "Beachfront (east view), Oak Island, NC",
        "start": "202411181200",
        "end": "202411181230",
    },
    {
        "slug": "hampton_inn_vb",
        "name": "Hampton Inn Oceanfront South at Virginia Beach",
        "start": "202605151200",
        "end": "202605151230",
    },
]


def main() -> int:
    import pywebcoos

    out_root = ROOT / "data" / "webcoos" / "video_archive_curated"
    log_path = ROOT / "outputs" / "webcoos_empty_cams_retry.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat()} {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    api = pywebcoos.API(get_webcoos_token(), verbose=False)
    log("API OK")
    for spec in SPECS:
        save_dir = out_root / spec["slug"]
        save_dir.mkdir(parents=True, exist_ok=True)
        try:
            log(f"DOWNLOAD {spec['name']} {spec['start']}-{spec['end']} -> {save_dir}")
            api.download(
                spec["name"],
                "video-archive",
                spec["start"],
                spec["end"],
                interval=1,
                save_dir=str(save_dir),
            )
            status = "ok"
            err = ""
        except Exception as e:
            status = "error"
            err = f"{type(e).__name__}: {e}"
            log(f"  FAILED {err}")
        files = [p for p in save_dir.rglob("*") if p.is_file()]
        nbytes = sum(p.stat().st_size for p in files)
        log(f"  -> status={status} n_files={len(files)} bytes={nbytes}")
    log("DONE downloads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
