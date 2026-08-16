"""Clone XBeach and create idealized parameter scan templates."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

XBEACH_REPO = "https://github.com/openearth/xbeach.git"


def clone_xbeach(dest: Path) -> None:
    if (dest / "xbeach").exists():
        print(f"XBeach already cloned at {dest / 'xbeach'}")
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", XBEACH_REPO, str(dest / "xbeach")], check=False)


def write_template_params(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = out_dir / "params.txt"
    params.write_text(
        "# Idealized barred beach XBeach template\n"
        "morfac = 1\n"
        "nx = 200\n"
        "ny = 1\n"
        "xfile = x.grd\n"
        "yfile = y.grd\n"
        "depfile = dep.grd\n"
        "wavefile = wave.bnd\n"
        "timestep = 0.05\n"
        "tstop = 3600\n"
        "Hrms = 2.0\n"
        "Trep = 8.0\n"
        "dir = 0\n"
        "thetamin = -20\n"
        "thetamax = 20\n"
        "single_dir = 1\n"
        "front = file\n"
        "back = abs_1d\n"
        "left = Neumann\n"
        "right = Neumann\n",
        encoding="utf-8",
    )
    scan = out_dir / "parameter_scan.yaml"
    scan.write_text(
        "scan:\n"
        "  Hrms: [1.0, 1.5, 2.0, 2.5]\n"
        "  Trep: [6, 8, 10, 12]\n"
        "  bar_height: [0.5, 1.0, 1.5]\n"
        "notes: |\n"
        "  FUNWAVE setup requires Fortran compiler + MPI.\n"
        "  See https://funwave.temple.edu/ for installation.\n"
        "  This template supports offline parameter design before HPC runs.\n",
        encoding="utf-8",
    )
    runner = out_dir / "run_scan.ps1"
    runner.write_text(
        "# XBeach parameter scan runner (requires built xbeach binary)\n"
        "$xb = Join-Path $PSScriptRoot '..\\..\\repos\\xbeach\\xbeach\\xbeach.exe'\n"
        "if (-not (Test-Path $xb)) { Write-Host 'Build XBeach first'; exit 1 }\n"
        "Write-Host 'Run individual cases from params.txt templates'\n",
        encoding="utf-8",
    )
    print(f"Templates written to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clone", action="store_true")
    args = parser.parse_args()
    repo_dest = Path("repos")
    sim_dir = Path("scripts/simulation/xbeach_templates")
    if args.clone:
        clone_xbeach(repo_dest)
    write_template_params(sim_dir)


if __name__ == "__main__":
    main()
