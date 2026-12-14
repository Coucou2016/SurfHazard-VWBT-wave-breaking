"""Poll an existing CDS job and download when successful. Does NOT submit new requests."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

DEFAULT_JID = "1ece58ae-b57e-4cf7-8b6b-98811606620d"
DEFAULT_OUT = Path("data/era5/era5_E_Huangcuo_Xiamen_2024_02.nc")
DEFAULT_LOG = Path("outputs/era5_E_2024_02_wait.log")


def cds_headers():
    rc = (Path.home() / ".cdsapirc").read_text(encoding="utf-8")
    url = "https://cds.climate.copernicus.eu/api"
    key = None
    for line in rc.splitlines():
        if line.startswith("key:"):
            key = line.split(":", 1)[1].strip()
        if line.startswith("url:"):
            url = line.split(":", 1)[1].strip()
    return url, {"PRIVATE-TOKEN": key, "Accept": "application/json"}


def log(msg: str, log_path: Path) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {msg}"
    print(line, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_json(url, headers, timeout=60):
    last = None
    for i in range(6):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(min(30, 2**i))
    raise last


def find_href(obj):
    if isinstance(obj, dict):
        href = obj.get("href")
        if isinstance(href, str) and href.startswith("http"):
            return href
        for v in obj.values():
            h = find_href(v)
            if h:
                return h
    elif isinstance(obj, list):
        for v in obj:
            h = find_href(v)
            if h:
                return h
    return None


def download_result(href: str, out: Path, headers: dict, log_path: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading {href[:120]}...", log_path)
    with requests.get(href, stream=True, timeout=600) as r:
        r.raise_for_status()
        with out.open("wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
    # CDS often returns a ZIP of oper+wave streams; keep as-is (matches Jan .nc-on-disk convention).
    log(f"Saved: {out} ({out.stat().st_size / 1e6:.3f} MB) magic={out.read_bytes()[:2]!r}", log_path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--job-id", default=DEFAULT_JID)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p.add_argument("--poll-s", type=int, default=120)
    args = p.parse_args()

    out: Path = args.out
    log_path: Path = args.log
    jid: str = args.job_id

    if out.exists() and out.stat().st_size > 1000:
        log(f"already exists {out} bytes={out.stat().st_size}", log_path)
        return 0

    url, headers = cds_headers()
    log(f"watching job {jid} -> {out}", log_path)
    while True:
        try:
            d = get_json(f"{url}/retrieve/v1/jobs/{jid}", headers)
            st = d.get("status")
            log(f"status={st}", log_path)
            if st == "successful":
                res = get_json(f"{url}/retrieve/v1/jobs/{jid}/results", headers)
                href = find_href(res)
                if not href:
                    log(f"ERROR no download href; payload={json.dumps(res)[:800]}", log_path)
                    return 2
                download_result(href, out, headers, log_path)
                return 0
            if st in ("failed", "rejected", "dismissed", "expired"):
                log(f"terminal status {st}: {json.dumps(d)[:500]}", log_path)
                return 1
            time.sleep(args.poll_s)
        except Exception as e:
            log(f"poll error {type(e).__name__}: {e}", log_path)
            time.sleep(60)


if __name__ == "__main__":
    raise SystemExit(main())
