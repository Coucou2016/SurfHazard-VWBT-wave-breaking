"""Try a small Copernicus Marine subset; write markdown report (no secrets)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "copernicus"
OUT.mkdir(parents=True, exist_ok=True)
REPORT = OUT / "cmems_attempt_report.md"
LOG = ROOT / "outputs" / "cmems_attempt.log"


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
    lines = ["# Copernicus Marine attempt", f"- time: __NOW__"]
    user = os.environ.get("COPERNICUSMARINE_USERNAME")
    pwd = os.environ.get("COPERNICUSMARINE_PASSWORD")
    lines += [f"- user_set={bool(user)}", f"- pwd_set={bool(pwd)}"]
    print(f"user_set={bool(user)} pwd_set={bool(pwd)}", flush=True)
    if not user or not pwd:
        lines.append("- status: missing credentials in accounts/.env")
        REPORT.write_text("\n".join(lines).replace("__NOW__", __import__("datetime").datetime.now().isoformat()), encoding="utf-8")
        return 1
    try:
        import copernicusmarine
    except Exception:
        import subprocess
        print("pip install copernicusmarine...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "copernicusmarine", "-q"])
        import copernicusmarine

    target = OUT / "wave_subset_huangcuo_2024w1.nc"
    try:
        print("subset start", flush=True)
        kwargs = dict(
            dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i",
            variables=["VHM0", "VTPK", "VMDR"],
            minimum_longitude=117.63,
            maximum_longitude=118.63,
            minimum_latitude=23.93,
            maximum_latitude=24.93,
            start_datetime="2024-01-01T00:00:00",
            end_datetime="2024-01-07T23:59:59",
            output_filename=str(target),
        )
        # Prefer explicit creds if API accepts them
        try:
            copernicusmarine.subset(**kwargs, username=user, password=pwd)
        except TypeError:
            os.environ["COPERNICUSMARINE_SERVICE_USERNAME"] = user
            os.environ["COPERNICUSMARINE_SERVICE_PASSWORD"] = pwd
            copernicusmarine.subset(**kwargs)
        sz = target.stat().st_size if target.exists() else 0
        lines += ["- status: ok", f"- file: {target.name}", f"- bytes: {sz}"]
        print(f"OK bytes={sz}", flush=True)
        code = 0
    except Exception as e:
        lines += ["- status: failed", f"- error_type: {type(e).__name__}", f"- error: {e}"]
        print(f"FAIL {type(e).__name__}: {e}", flush=True)
        code = 2
    REPORT.write_text("\n".join(lines).replace("__NOW__", __import__("datetime").datetime.now().isoformat()), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
