"""Extract offshore-directed velocity and setup gradient from Currituck XBeach xboutput.nc.

Does not claim a 324-scenario sweep. Does not run xbeach.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_paths import repo_root  # noqa: E402

SCENARIOS = ["low_swell", "median", "high", "storm"]


def _open_nc(path: Path):
    try:
        import xarray as xr
        return xr.open_dataset(path), "xarray"
    except Exception:
        pass
    try:
        import netCDF4 as nc
        return nc.Dataset(str(path)), "netCDF4"
    except Exception:
        return None, None


def _arr(ds, backend: str, *names: str):
    for name in names:
        try:
            if backend == "xarray":
                if name in ds.variables or name in ds.data_vars:
                    return np.asarray(ds[name].values), name
            else:
                if name in ds.variables:
                    return np.asarray(ds.variables[name][:]), name
        except Exception:
            continue
    return None, None


def _varnames(ds, backend: str) -> list[str]:
    if backend == "xarray":
        return list(ds.data_vars) + [c for c in ds.coords]
    return list(ds.variables.keys())


def _last2d(a: np.ndarray) -> np.ndarray | None:
    a = np.asarray(a, dtype=float)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        return a[-1]
    if a.ndim == 4:
        return a[-1, 0] if a.shape[1] == 1 else a[-1].mean(axis=0)
    return None


def summarize(path: Path) -> dict:
    ds, backend = _open_nc(path)
    if ds is None:
        raise RuntimeError("no netCDF backend")
    try:
        names = _varnames(ds, backend)
        u, u_name = _arr(ds, backend, "u_mean", "umean", "u", "uu", "ue")
        v, v_name = _arr(ds, backend, "v_mean", "vmean", "v", "vv", "ve")
        zs, zs_name = _arr(ds, backend, "zs_mean", "zsmean", "zs")
        h, h_name = _arr(ds, backend, "H_mean", "Hmean", "H", "Hrms")
        row = {
            "scenario": path.parent.name,
            "file": str(path).replace("\\", "/"),
            "backend": backend,
            "u_var": u_name or "",
            "v_var": v_name or "",
            "zs_var": zs_name or "",
            "H_var": h_name or "",
            "u_max": "",
            "u_min": "",
            "u_offshore_max": "",
            "v_max_abs": "",
            "setup_grad_max": "",
            "zs_alongshore_range": "",
            "H_mean": "",
            "H_max": "",
            "sign_convention": (
                "x increases from offshore boundary (x=0) toward shore (see x.grd); "
                "u>0 onshore, u<0 offshore-directed. u_offshore_max = max(-u)."
            ),
            "note": "",
            "variables": ",".join(names[:50]),
        }
        notes = []
        if u is not None:
            u = np.asarray(u, dtype=float)
            if np.all(~np.isfinite(u)):
                notes.append("u present but all NaN")
            else:
                row["u_max"] = round(float(np.nanmax(u)), 6)
                row["u_min"] = round(float(np.nanmin(u)), 6)
                row["u_offshore_max"] = round(float(np.nanmax(-u)), 6)
        else:
            notes.append("no u/u_mean variable")
        if v is not None:
            v = np.asarray(v, dtype=float)
            if np.any(np.isfinite(v)):
                row["v_max_abs"] = round(float(np.nanmax(np.abs(v))), 6)
        if zs is not None:
            z2 = _last2d(zs)
            if z2 is not None and z2.ndim == 2 and z2.shape[0] > 2:
                # alongshore = axis 0 (ny), cross-shore = axis 1 (nx)
                z_y = np.nanmean(z2, axis=1)
                gy = np.gradient(z_y)
                row["setup_grad_max"] = round(float(np.nanmax(np.abs(gy))), 8)
                row["zs_alongshore_range"] = round(float(np.nanmax(z_y) - np.nanmin(z_y)), 6)
            elif z2 is None:
                notes.append("zs not 2D/3D")
        if h is not None:
            h = np.asarray(h, dtype=float)
            if np.any(np.isfinite(h)):
                row["H_mean"] = round(float(np.nanmean(h)), 6)
                row["H_max"] = round(float(np.nanmax(h)), 6)
        row["note"] = "; ".join(notes)
        return row
    finally:
        try:
            ds.close()
        except Exception:
            pass


def write_md(path: Path, rows: list[dict], backend_ok: bool) -> None:
    lines = [
        "# Currituck xboutput.nc flow extract",
        "",
        "Week 3 extract-only. **No new XBeach runs. Not a 324-scenario sweep.** "
        "Four existing `xboutput.nc` files under `outputs/simulation/currituck_real/{low_swell,median,high,storm}/`.",
        "",
        "## Sign convention",
        "",
        "`x.grd` runs 0 … 297.5 m (dx=2.5). XBeach `front` is the offshore wave boundary at x=0; "
        "x increases onshore. Therefore **u > 0 is onshore** and **u < 0 is offshore-directed**. "
        "`u_offshore_max` is max(−u). Alongshore setup gradient is d(mean_x zs)/dy on the last time slice "
        "(or `zs_mean` if present).",
        "",
        "`nglobalvar` stored H, zs, D; `nmeanvar` stored H, zs, u — so velocity may appear as `u_mean` rather than `u`. "
        "Historical JSON `u_max=NaN` is consistent with looking at instantaneous `u` when only means were written.",
        "",
    ]
    if not backend_ok:
        lines += [
            "## Status: skipped",
            "",
            "Neither xarray nor netCDF4 imported. Install into `vwbt-case`: `pip install netCDF4`.",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        return
    lines += ["## Results", ""]
    for r in rows:
        lines += [
            f"### {r.get('scenario')}",
            "",
            f"- file: `{r.get('file')}`",
            f"- backend: {r.get('backend')}; vars used: u=`{r.get('u_var')}` zs=`{r.get('zs_var')}` H=`{r.get('H_var')}`",
            f"- u_min / u_max / u_offshore_max: {r.get('u_min')} / {r.get('u_max')} / {r.get('u_offshore_max')}",
            f"- |v|_max: {r.get('v_max_abs')}",
            f"- setup_grad_max: {r.get('setup_grad_max')}; zs alongshore range: {r.get('zs_alongshore_range')}",
            f"- H_mean / H_max: {r.get('H_mean')} / {r.get('H_max')}",
            f"- note: {r.get('note') or '(none)'}",
            "",
        ]
    lines += [
        "Do not interpret these four cases as a calibrated 324-member ensemble.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    root = repo_root()
    sim_root = root / "outputs" / "simulation" / "currituck_real"
    out_csv = root / "outputs" / "simulation" / "currituck_real_extracted_flow.csv"
    out_md = root / "outputs" / "simulation" / "currituck_real_extracted_flow.md"
    skip_md = root / "outputs" / "simulation" / "currituck_real_netcdf_skip.md"

    rows = []
    missing_backend = False
    found_any = False
    for sc in SCENARIOS:
        nc_path = sim_root / sc / "xboutput.nc"
        if not nc_path.exists():
            rows.append({"scenario": sc, "file": str(nc_path), "note": "xboutput.nc missing"})
            continue
        found_any = True
        try:
            rows.append(summarize(nc_path))
        except RuntimeError as exc:
            if "no netCDF backend" in str(exc):
                missing_backend = True
                rows.append({"scenario": sc, "file": str(nc_path), "note": "netCDF backend missing"})
            else:
                rows.append({"scenario": sc, "file": str(nc_path), "note": str(exc)[:200]})

    if missing_backend and not any(r.get("backend") for r in rows):
        skip_md.parent.mkdir(parents=True, exist_ok=True)
        skip_md.write_text(
            "\n".join([
                "# Currituck xboutput.nc extraction skipped",
                "",
                "`xboutput.nc` exists for low_swell / median / high / storm,",
                "but neither **xarray** nor **netCDF4** imported.",
                "",
                "Install: `python -m pip install netCDF4` in `vwbt-case`, then rerun",
                "`python scripts/simulation/extract_currituck_flow.py`.",
                "",
            ]),
            encoding="utf-8",
        )
        write_md(out_md, rows, backend_ok=False)
        print(f"SKIP: no netCDF backend. Wrote {skip_md}")
        return

    if not found_any:
        print("No xboutput.nc files found.")
        write_md(out_md, rows, backend_ok=True)
        return

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    write_md(out_md, rows, backend_ok=True)
    if skip_md.exists():
        skip_md.write_text(
            "# netCDF extract succeeded — see currituck_real_extracted_flow.md\n",
            encoding="utf-8",
        )
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_md}")
    print(json.dumps(rows, indent=2)[:2500])


if __name__ == "__main__":
    main()
