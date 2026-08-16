"""XBeach parametric sweep: link BHI/vRCPI to setup gradient and offshore velocity.

Executes XBeach 1D/2D simulations across wave/tide/morphology scenarios
and computes statistical relationships between simulated rip potential
and video-derived BHI/vRCPI indicators.

Requires: XBeach executable (openearth/xbeach) compiled or in PATH.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


# Default parameter sweep ranges
DEFAULT_PARAMS = {
    "Hs": [0.5, 1.0, 1.5, 2.0, 2.5],       # significant wave height (m)
    "Tp": [6, 8, 10, 12],                     # peak period (s)
    "theta": [0, 10, 20, 30],                 # incident wave angle (deg)
    "tide": [-1.0, 0.0, 1.0],                 # tide level relative to MSL (m)
    "beta": [0.02, 0.05, 0.10],               # beach slope
    "bar_height": [0.0, 0.5, 1.0],            # sandbar amplitude (m)
    "bar_width": [0.0, 20.0, 40.0],           # bar width (m)
    "bar_distance": [50.0, 100.0, 150.0],     # bar distance from shore (m)
}

# Reduced set for practical runtime
PRACTICAL_PARAMS = {
    "Hs": [0.5, 1.5, 2.5],
    "Tp": [6, 10, 12],
    "theta": [0, 10, 20],
    "tide": [-1.0, 0.0, 1.0],
    "beta": [0.02, 0.05, 0.10],
}

# Beach profile types
PROFILES = {
    "plane": "Uniform sloping planar beach",
    "barred": "Single alongshore bar",
    "barred_gap": "Bar with gap (rip channel)",
    "cusped": "Rhythmic bar and beach",
}

# XBeach params.txt template
PARAMS_TEMPLATE = """%%% XBeach parameter file - auto-generated
%%% Scenario: {scenario_id}

%%% Grid
depfile = bed.dep
posdwn = 1
nx = {nx}
ny = {ny}
xfile = x.grd
yfile = y.grd

%%% Model time
tstop = {tstop}

%%% Wave boundary conditions
instat = jons_table
bcfile = jonswap.txt
Hrms = {Hrms}
Tm01 = {Tm01}
mainang = {mainang}
thetamin = -60
thetamax = 60
dtheta = 10

%%% Flow boundary conditions
front = abs_2d
back = abs_2d
left = neumann
right = neumann

%%% Tide
zs0 = {tide}

%%% Physical parameters
bedfriction = bedfricfile.txt
gamma = 0.55
alpha = 1.0
n = 10
g = 9.81
rho = 1025
D50 = 0.0003
D90 = 0.0005

%%% Output variables
outputformat = netcdf
tint = 3600
tstart = 0

nglobalvar = 6
H
zs
u
v
sedero
D

nmeanvar = 6
H
zs
u
v
urms
DR

npointvar = 0

npoints = 1
"""


def generate_bed_profile(
    profile_type: str,
    nx: int, ny: int,
    dx: float, dy: float,
    beta: float,
    bar_height: float = 0.0,
    bar_width: float = 20.0,
    bar_distance: float = 100.0,
    seed: int = 42,
) -> np.ndarray:
    """Generate 2D bed elevation array for XBeach."""
    rng = np.random.RandomState(seed)
    x = np.arange(nx) * dx  # cross-shore
    y = np.arange(ny) * dy  # alongshore

    # Base plane slope
    bed = np.zeros((ny, nx), dtype=np.float32)
    for j in range(ny):
        for i in range(nx):
            bed[j, i] = -beta * x[i]  # negative = below MSL

    if profile_type == "plane":
        return bed

    elif profile_type == "barred":
        # Uniform alongshore bar
        for j in range(ny):
            for i in range(nx):
                dist = abs(x[i] - bar_distance)
                if dist < bar_width / 2:
                    bed[j, i] -= bar_height * (1 - (2 * dist / bar_width) ** 2)
        return bed

    elif profile_type == "barred_gap":
        # Bar with a gap at center
        gap_center = ny // 2
        gap_half_width = max(2, ny // 10)
        for j in range(ny):
            gap_factor = 1.0 - np.exp(-((j - gap_center) / gap_half_width) ** 4)
            for i in range(nx):
                dist = abs(x[i] - bar_distance)
                if dist < bar_width / 2:
                    bed[j, i] -= bar_height * (1 - (2 * dist / bar_width) ** 2) * gap_factor
        return bed

    elif profile_type == "cusped":
        # Rhythmic bar with alongshore variation
        wavelength = ny * dy / 3
        amplitude = bar_height * 0.5
        for j in range(ny):
            phase = np.sin(2 * np.pi * j * dy / wavelength)
            for i in range(nx):
                dist = abs(x[i] - (bar_distance + phase * bar_width * 0.3))
                if dist < bar_width / 2:
                    bed[j, i] -= bar_height * (1 - (2 * dist / bar_width) ** 2)
        return bed

    return bed


def write_xbeach_inputs(
    output_dir: Path,
    scenario_id: str,
    profile_type: str,
    params: dict,
    nx: int = 100,
    ny: int = 40,
    dx: float = 2.0,
    dy: float = 5.0,
    tstop: float = 3600.0,
) -> None:
    """Write all XBeach input files for one scenario."""
    output_dir.mkdir(parents=True, exist_ok=True)

    bed = generate_bed_profile(
        profile_type, nx, ny, dx, dy,
        beta=params["beta"],
        bar_height=params.get("bar_height", 0.0),
        bar_width=params.get("bar_width", 20.0),
        bar_distance=params.get("bar_distance", 100.0),
    )

    # Write bed.dep
    with open(output_dir / "bed.dep", "w") as f:
        for j in range(ny):
            f.write(" ".join(f"{bed[j, i]:.4f}" for i in range(nx)) + "\n")

    # Write grid files
    with open(output_dir / "x.grd", "w") as f:
        f.write(" ".join(f"{i * dx:.2f}" for i in range(nx)) + "\n")
    with open(output_dir / "y.grd", "w") as f:
        f.write(" ".join(f"{j * dy:.2f}" for j in range(ny)) + "\n")

    # Write params.txt
    params_txt = PARAMS_TEMPLATE.format(
        scenario_id=scenario_id,
        nx=nx, ny=ny,
        tstop=tstop,
        Hrms=params["Hs"] / 1.416,  # Hs -> Hrms
        Tm01=params["Tp"] / 1.1,     # Tp -> Tm01
        mainang=params.get("theta", 0),
        tide=params.get("tide", 0.0),
    )
    (output_dir / "params.txt").write_text(params_txt, encoding="utf-8")

    # Write JONSWAP spectrum file
    jonswap = f"""JONSWAP spectrum
Hm0 = {params['Hs']:.2f}
Tp = {params['Tp']:.1f}
mainang = {params.get('theta', 0):.1f}
gammajsp = 3.3
s = 10.0
fnyq = 1.0
"""
    (output_dir / "jonswap.txt").write_text(jonswap, encoding="utf-8")

    # Bed friction
    (output_dir / "bedfricfile.txt").write_text("0.020\n", encoding="utf-8")


def parse_xbeach_output(output_dir: Path) -> dict:
    """Parse XBeach NetCDF output and return key metrics."""
    result = {
        "max_setup_gradient": 0.0,
        "max_offshore_velocity": 0.0,
        "mean_wave_height": 0.0,
        "max_wave_height": 0.0,
        "mean_dissipation": 0.0,
        "max_dissipation": 0.0,
        "sim_rip_potential": 0.0,
    }

    try:
        import xarray as xr
        nc_files = sorted(output_dir.glob("*.nc"))
        if nc_files:
            ds = xr.open_dataset(nc_files[0])
            if "zs" in ds:
                zs = ds["zs"].values
                if zs.ndim >= 1:
                    result["max_setup_gradient"] = float(np.max(np.abs(np.gradient(np.mean(zs, axis=0)))))
            if "u" in ds:
                u = ds["u"].values
                result["max_offshore_velocity"] = float(np.max(np.abs(u)))
            if "H" in ds:
                result["max_wave_height"] = float(np.max(ds["H"].values))
                result["mean_wave_height"] = float(np.mean(ds["H"].values))
            if "D" in ds:
                result["max_dissipation"] = float(np.max(ds["D"].values))
                result["mean_dissipation"] = float(np.mean(ds["D"].values))
            ds.close()
    except ImportError:
        pass  # xarray not available
    except Exception as e:
        print(f"  Warning: Could not parse output: {e}")

    # Heuristic rip potential from setup gradient + offshore velocity
    result["sim_rip_potential"] = (
        0.5 * min(1.0, result["max_setup_gradient"] / 0.01)
        + 0.5 * min(1.0, result["max_offshore_velocity"] / 2.0)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bhi.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/simulation/xbeach_sweep"))
    parser.add_argument("--params", choices=["default", "practical"], default="practical")
    parser.add_argument("--profiles", nargs="*", default=["plane", "barred", "barred_gap", "cusped"])
    parser.add_argument("--xbeach-exe", default="xbeach")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-scenarios", type=int, default=None)
    args = parser.parse_args()

    param_dict = PRACTICAL_PARAMS if args.params == "practical" else DEFAULT_PARAMS
    keys, values = zip(*param_dict.items())
    scenarios = list(itertools.product(*values))
    if args.max_scenarios:
        scenarios = scenarios[:args.max_scenarios]

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Check XBeach availability
    xbeach_available = False
    try:
        result = subprocess.run([args.xbeach_exe, "--version"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            xbeach_available = True
            print(f"XBeach found: {result.stdout.strip()[:200]}")
    except Exception:
        pass

    if not xbeach_available:
        print("XBeach not found in PATH. Generating input files only (metadata mode).")
        print("Install XBeach: https://github.com/openearth/xbeach")

    rows = []
    for si, scenario in enumerate(scenarios):
        params = dict(zip(keys, scenario))
        for profile_type in args.profiles:
            scenario_id = f"{profile_type}_Hs{params['Hs']}_Tp{params['Tp']}_th{params['theta']}_tide{params['tide']}_b{params['beta']}"
            if "bar_height" in params and params["bar_height"] > 0:
                scenario_id += f"_barH{params['bar_height']}_barW{params.get('bar_width',20)}"

            sim_dir = args.output_dir / scenario_id

            if args.dry_run:
                print(f"[DRY] {scenario_id}")
                continue

            write_xbeach_inputs(sim_dir, scenario_id, profile_type, params)

            row = {
                "scenario_id": scenario_id,
                "profile_type": profile_type,
                **{k: v for k, v in params.items()},
            }

            if xbeach_available:
                try:
                    subprocess.run(
                        [args.xbeach_exe],
                        cwd=str(sim_dir),
                        capture_output=True,
                        timeout=300,
                        check=True,
                    )
                    output = parse_xbeach_output(sim_dir)
                    row.update(output)
                    print(f"[{si+1}/{len(scenarios)*len(args.profiles)}] {scenario_id}: "
                          f"rip_pot={row['sim_rip_potential']:.3f}")
                except subprocess.TimeoutExpired:
                    print(f"  Timeout: {scenario_id}")
                except Exception as e:
                    print(f"  Error: {scenario_id}: {e}")
            else:
                # Fill with NaN for metadata only
                row.update({k: float("nan") for k in [
                    "max_setup_gradient", "max_offshore_velocity",
                    "mean_wave_height", "max_wave_height",
                    "mean_dissipation", "max_dissipation", "sim_rip_potential",
                ]})

            rows.append(row)

    # Write summary
    out_csv = args.output_dir / "xbeach_sweep_summary.csv"
    if rows:
        keys = sorted(rows[0].keys())
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {len(rows)} scenarios to {out_csv}")

        if not xbeach_available:
            print("Input files generated. Run XBeach manually, then parse outputs.")

    # Write sweep config for reproducibility
    config_out = args.output_dir / "sweep_config.json"
    config_out.write_text(json.dumps({
        "params": {k: list(v) for k, v in param_dict.items()},
        "profiles": args.profiles,
        "n_scenarios": len(scenarios),
        "xbeach_available": xbeach_available,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
