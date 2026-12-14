"""Slightly expand the Huangcuo CMEMS smoke subset (same bbox, 2 weeks)."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "copernicus"
OUT.mkdir(parents=True, exist_ok=True)
REPORT = OUT / "cmems_attempt_report.md"


def load_env() -> None:
    envp = ROOT / "accounts" / ".env"
    if not envp.exists():
        return
    for line in envp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def main() -> int:
    load_env()
    user = os.environ.get("COPERNICUSMARINE_USERNAME")
    pwd = os.environ.get("COPERNICUSMARINE_PASSWORD")
    if not user or not pwd:
        print("missing CMEMS credentials", flush=True)
        return 1
    import copernicusmarine

    target = OUT / "wave_subset_huangcuo_2024w1w2.nc"
    print("subset expand start", flush=True)
    kwargs = dict(
        dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
        variables=["VHM0", "VTPK", "VMDR"],
        minimum_longitude=117.63,
        maximum_longitude=118.63,
        minimum_latitude=23.93,
        maximum_latitude=24.93,
        start_datetime="2024-01-01T00:00:00",
        end_datetime="2024-01-14T23:59:59",
        output_filename=str(target),
    )
    try:
        copernicusmarine.subset(**kwargs, username=user, password=pwd)
    except TypeError:
        os.environ["COPERNICUSMARINE_SERVICE_USERNAME"] = user
        os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"] = pwd
        copernicusmarine.subset(**kwargs)
    sz = target.stat().st_size if target.exists() else 0
    print(f"OK {target.name} bytes={sz}", flush=True)
    old = REPORT.read_text(encoding="utf-8") if REPORT.exists() else "# Copernicus Marine attempt\n"
    extra = (
        f"\n## Expand (same area)\n"
        f"- time: {datetime.now().isoformat()}\n"
        f"- file: {target.name}\n"
        f"- window: 2024-01-01 .. 2024-01-14\n"
        f"- bytes: {sz}\n"
        f"- status: ok\n"
    )
    REPORT.write_text(old.rstrip() + "\n" + extra, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
