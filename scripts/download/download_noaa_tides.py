"""Download NOAA CO-OPS tide predictions for the actual VWBT / WebCOOS US cameras.

Old Waikiki (1612340) and Huntington (9410680) files are retained under data/tides/
but do NOT match VWBT sites A–D. See STATUS.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.parse
import urllib.request
from pathlib import Path

# Stations nearest to REAL cameras (Yin et al. 2025 Table 2 / WebCOOS).
STATIONS = {
    "duck_frf_currituck": {
        "id": "8651370",
        "name": "Duck, NC (FRF pier)",
        "for_cameras": ["currituck_hampton_inn"],
        "lat": 36.1833,
        "lon": -75.7467,
        "note": "Closest long-term CO-OPS/FRF gauge to Corolla/Currituck Hampton Inn",
    },
    "oregon_inlet_jennette": {
        "id": "8652587",
        "name": "Oregon Inlet Marina, NC",
        "for_cameras": ["jennette_north", "jennette_south"],
        "lat": 35.7950,
        "lon": -75.5483,
        "note": "Closest CO-OPS station to Jennette's Pier, Nags Head",
    },
    "southport_oakisland": {
        "id": "8659084",
        "name": "Southport, NC",
        "for_cameras": ["oakisland_east", "oakisland_west"],
        "lat": 33.9150,
        "lon": -78.0194,
        "note": "Closest standard CO-OPS station to Oak Island, NC",
    },
    "port_aransas_horace": {
        "id": "8775237",
        "name": "Port Aransas, TX",
        "for_cameras": ["horace_caldwell"],
        "lat": 27.8397,
        "lon": -97.0725,
        "note": "CO-OPS station for Port Aransas / Horace Caldwell Pier",
    },
    "point_reyes_tmmc": {
        "id": "9415020",
        "name": "Point Reyes, CA",
        "for_cameras": ["tmmc_prls"],
        "lat": 37.9967,
        "lon": -122.9770,
        "note": "CO-OPS station at Point Reyes (WebCOOS tmmc_prls)",
    },
}

# Legacy mismatched downloads (kept on disk; do not use for VWBT A–D).
LEGACY_MISMATCH = {
    "waikiki": {"id": "1612340", "reason": "No VWBT Waikiki camera; pack C is Horace Caldwell, TX"},
    "huntington": {"id": "9410680", "reason": "No VWBT Huntington camera; pack D is tmmc_prls Point Reyes, CA"},
}


def fetch_tides(station_id: str, begin: str, end: str) -> list[dict]:
    params = urllib.parse.urlencode({
        "product": "predictions",
        "application": "surfhazard",
        "begin_date": begin.replace("-", ""),
        "end_date": end.replace("-", ""),
        "datum": "MLLW",
        "station": station_id,
        "time_zone": "gmt",
        "units": "metric",
        "interval": "h",
        "format": "json",
    })
    url = f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "surfhazard/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode())
    if "error" in data:
        raise RuntimeError(data["error"].get("message", str(data["error"])))
    return data.get("predictions", [])


def fetch_year_chunks(station_id: str, begin_year: int, end_year: int) -> list[dict]:
    """CO-OPS predictions API is more reliable in ~1-year chunks."""
    all_rows: list[dict] = []
    for year in range(begin_year, end_year + 1):
        b = f"{year}0101"
        e = f"{year}1231"
        print(f"    {station_id} {b}-{e} ...")
        all_rows.extend(fetch_tides(station_id, b, e))
    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/tides"))
    parser.add_argument("--begin-year", type=int, default=2023)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--legacy", action="store_true", help="Also re-download mismatched Waikiki/Huntington")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "legacy_mismatch": LEGACY_MISMATCH,
        "stations": {},
    }
    for key, st in STATIONS.items():
        print(f"Fetching {st['name']} ({st['id']}) for {st['for_cameras']}...")
        try:
            preds = fetch_year_chunks(st["id"], args.begin_year, args.end_year)
        except Exception as exc:
            print(f"  FAILED: {exc}")
            manifest["stations"][key] = {**st, "status": f"error: {exc}", "n": 0}
            continue
        out = args.output_dir / f"{key}_{st['id']}_tides.csv"
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["t", "v"] if preds else [])
            if preds:
                w.writeheader()
                w.writerows(preds)
        print(f"  {len(preds)} records -> {out}")
        manifest["stations"][key] = {
            **st,
            "status": "ok",
            "n": len(preds),
            "file": str(out).replace("\\", "/"),
        }

    if args.legacy:
        for key, st in LEGACY_MISMATCH.items():
            print(f"[legacy mismatch] {key} {st['id']}")
            try:
                preds = fetch_year_chunks(st["id"], args.begin_year, args.end_year)
            except Exception as exc:
                print(f"  FAILED: {exc}")
                continue
            out = args.output_dir / f"{key}_{st['id']}_tides.csv"
            with out.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["t", "v"] if preds else [])
                if preds:
                    w.writeheader()
                    w.writerows(preds)

    man_path = args.output_dir / "tide_station_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    note = args.output_dir / "README_STATION_MATCH.md"
    note.write_text(
        "\n".join([
            "# Tide files vs VWBT cameras",
            "",
            "Legacy files `waikiki_1612340_tides.csv` and `huntington_9410680_tides.csv`",
            "were downloaded under the **wrong** A–F mapping (Waikiki/Huntington).",
            "VWBT pack C is Horace Caldwell (Port Aransas, TX); pack D is tmmc_prls (Point Reyes, CA).",
            "",
            "Use the `*_tides.csv` files listed in `tide_station_manifest.json` instead.",
            "China sites (Huangcuo, Xisha Bay) have no NOAA CO-OPS station.",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"Manifest: {man_path}")


if __name__ == "__main__":
    main()
