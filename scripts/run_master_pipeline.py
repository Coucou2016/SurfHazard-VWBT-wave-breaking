#!/usr/bin/env python
"""SurfHazard Master Pipeline — execute all phases of the research workflow.

Phases:
  1. Download all public datasets
  2. Preprocess and extract features
  3. Compute BHI/vRCPI
  4. Cross-dataset validation
  5. Numerical simulation (XBeach)
  6. Generate paper figures
  7. Multi-site analysis

Usage:
  python scripts/run_master_pipeline.py --phase all
  python scripts/run_master_pipeline.py --phase 1-3
  python scripts/run_master_pipeline.py --phase download
  python scripts/run_master_pipeline.py --phase bhi
  python scripts/run_master_pipeline.py --phase figures
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run(cmd: list[str], desc: str, timeout: int = 3600) -> bool:
    """Run a command and report status."""
    print(f"\n{'='*60}")
    print(f"PHASE: {desc}")
    print(f"CMD: {' '.join(cmd)}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    try:
        result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), timeout=timeout)
        elapsed = time.perf_counter() - t0
        ok = result.returncode == 0
        status = "OK" if ok else f"FAILED (exit {result.returncode})"
        print(f"[{status}] {desc} ({elapsed:.0f}s)")
        return ok
    except subprocess.TimeoutExpired:
        print(f"[TIMEOUT] {desc}")
        return False
    except Exception as e:
        print(f"[ERROR] {desc}: {e}")
        return False


def phase_download() -> bool:
    """Phase 1: Download all public datasets."""
    all_ok = True

    # 1a. List VWBT files
    all_ok &= run(
        [PYTHON, "scripts/download/list_figshare_vwbt.py"],
        "List VWBT-9000 Figshare files", timeout=120)

    # 1b. Download VWBT Set_B (all sites)
    all_ok &= run(
        [PYTHON, "scripts/download/download_vwbt.py", "--all-set-b"],
        "Download VWBT Set_B all sites (A-F)", timeout=3600)

    # 1c. Download VWBT Set_A (all sites)
    all_ok &= run(
        [PYTHON, "scripts/download/download_vwbt.py", "--set-a-sites", "A", "B", "C", "D", "E", "F"],
        "Download VWBT Set_A all sites (A-F)", timeout=3600)

    # 1d. Download ERA5 CSV
    all_ok &= run(
        [PYTHON, "scripts/download/download_vwbt.py", "--era5"],
        "Download ERA5 CSV", timeout=300)

    # 1e. Download RipVIS
    all_ok &= run(
        [PYTHON, "scripts/download/download_ripvis.py"],
        "Download RipVIS from HuggingFace", timeout=7200)

    # 1f. Download RipAID
    all_ok &= run(
        [PYTHON, "scripts/download/download_ripaid.py"],
        "Download RipAID from Zenodo", timeout=3600)

    # 1g. NOAA tides
    all_ok &= run(
        [PYTHON, "scripts/download/download_noaa_tides.py"],
        "Download NOAA tide predictions", timeout=120)

    # 1h. NDBC buoys
    all_ok &= run(
        [PYTHON, "scripts/download/download_ndbc.py"],
        "Download NDBC buoy data", timeout=120)

    # 1i. Bathymetry
    all_ok &= run(
        [PYTHON, "scripts/download/download_bathymetry.py", "--method", "etopo1"],
        "Download ETOPO1 bathymetry", timeout=600)

    return all_ok


def phase_preprocess() -> bool:
    """Phase 2: Preprocess and extract features."""
    all_ok = True

    # 2a. Build VWBT master metadata
    all_ok &= run(
        [PYTHON, "scripts/download/build_vwbt_master_metadata.py"],
        "Build VWBT master metadata", timeout=300)

    # 2b. Build RipVIS index
    all_ok &= run(
        [PYTHON, "scripts/download/build_ripvis_index.py"],
        "Build RipVIS index", timeout=300)

    # 2c. Build RipAID index
    all_ok &= run(
        [PYTHON, "scripts/download/build_ripaid_index.py"],
        "Build RipAID index", timeout=600)

    return all_ok


def phase_bhi() -> bool:
    """Phase 3: Compute BHI and vRCPI."""
    all_ok = True

    # 3a. Compute BHI on Set_B
    all_ok &= run(
        [PYTHON, "scripts/features/compute_bhi.py"],
        "Compute BHI on VWBT Set_B", timeout=7200)

    # 3b. Compute BHI on Set_A (if available)
    if (PROJECT_ROOT / "data/vwbt/extracted/Set_A_site_D").exists():
        all_ok &= run(
            [PYTHON, "scripts/features/compute_set_a_bhi.py", "--max-videos", "100"],
            "Compute BHI on VWBT Set_A (sample)", timeout=3600)

    return all_ok


def phase_validate() -> bool:
    """Phase 4: Cross-dataset validation."""
    all_ok = True

    # 4a. Multi-site BHI analysis
    all_ok &= run(
        [PYTHON, "scripts/analysis/multi_site_bhi_analysis.py"],
        "Multi-site BHI analysis", timeout=120)

    # 4b. Cross-dataset validation
    all_ok &= run(
        [PYTHON, "scripts/analysis/cross_dataset_validation.py"],
        "Cross-dataset validation", timeout=300)

    return all_ok


def phase_simulation() -> bool:
    """Phase 5: Numerical simulation (XBeach sweep)."""
    return run(
        [PYTHON, "scripts/simulation/xbeach_parametric_sweep.py", "--params", "practical", "--dry-run"],
        "XBeach parametric sweep (dry run — input generation only)", timeout=300)


def phase_figures() -> bool:
    """Phase 6: Generate paper figures."""
    return run(
        [PYTHON, "scripts/analysis/generate_paper_figures.py"],
        "Generate paper Figures 1-6", timeout=300)


def phase_model() -> bool:
    """Phase 7: Train CRNN leave-one-site-out."""
    return run(
        [PYTHON, "scripts/models/train_crnn_losoo.py", "--epochs", "5"],
        "Train CRNN leave-one-site-out", timeout=3600)


PHASES = {
    "download": (phase_download, "Download all public datasets"),
    "preprocess": (phase_preprocess, "Preprocess and build indexes"),
    "bhi": (phase_bhi, "Compute BHI and vRCPI"),
    "validate": (phase_validate, "Cross-dataset validation"),
    "simulation": (phase_simulation, "Numerical simulation (XBeach)"),
    "figures": (phase_figures, "Generate paper figures"),
    "model": (phase_model, "Train CRNN model"),
    "all": (None, "Run all phases"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", choices=list(PHASES.keys()), default="all",
                        help="Pipeline phase to execute")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    args = parser.parse_args()

    print(f"SurfHazard Master Pipeline — {PHASES[args.phase][1]}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Python: {PYTHON}")

    if args.phase == "all":
        results = {}
        for name, (func, _desc) in PHASES.items():
            if name == "all":
                continue
            results[name] = func()
        print("\n" + "=" * 60)
        print("PIPELINE SUMMARY")
        print("=" * 60)
        for name, ok in results.items():
            print(f"  {name}: {'PASS' if ok else 'FAIL'}")
    else:
        func, _desc = PHASES[args.phase]
        if func:
            func()


if __name__ == "__main__":
    main()
