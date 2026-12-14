"""Submit ONE ERA5 monthly job async (no wait). Does not download."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import requests

SITES = {
    "E": {"name": "Huangcuo_Xiamen", "lat": 24.431, "lon": 118.132},
}
VARIABLES = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
    "peak_wave_period",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]

def cds_auth():
    rc = (Path.home() / ".cdsapirc").read_text(encoding="utf-8")
    url = "https://cds.climate.copernicus.eu/api"
    key = None
    for line in rc.splitlines():
        if line.startswith("key:"):
            key = line.split(":", 1)[1].strip()
        if line.startswith("url:"):
            url = line.split(":", 1)[1].strip()
    return url, {"PRIVATE-TOKEN": key, "Accept": "application/json", "Content-Type": "application/json"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--site", default="E")
    p.add_argument("--year", default="2024")
    p.add_argument("--month", type=int, required=True)
    p.add_argument("--job-json", type=Path, default=None)
    args = p.parse_args()
    site = args.site.upper()
    info = SITES[site]
    lat, lon = info["lat"], info["lon"]
    delta = 0.5
    area = [lat + delta, lon - delta, lat - delta, lon + delta]
    out = Path(f"data/era5/era5_{site}_{info['name']}_{args.year}_{args.month:02d}.nc")
    if out.exists() and out.stat().st_size > 1000:
        print(f"ALREADY {out} {out.stat().st_size}")
        return 0
    url, headers = cds_auth()
    payload = {
        "inputs": {
            "product_type": ["reanalysis"],
            "variable": VARIABLES,
            "year": [args.year],
            "month": [f"{args.month:02d}"],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(0, 24)],
            "area": area,
            "data_format": "netcdf",
            "download_format": "zip",
        }
    }
    endpoint = f"{url}/retrieve/v1/processes/reanalysis-era5-single-levels/execute"
    r = requests.post(endpoint, headers=headers, json=payload, timeout=120)
    print("HTTP", r.status_code)
    print(r.text[:1500])
    r.raise_for_status()
    d = r.json()
    jid = d.get("jobID") or d.get("job_id") or d.get("id")
    job_json = args.job_json or Path(f"outputs/era5_{site}_{args.year}_{args.month:02d}_job.json")
    job_json.parent.mkdir(parents=True, exist_ok=True)
    job_json.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print("JOB_ID", jid)
    print("OUT_TARGET", out)
    print("JOB_JSON", job_json)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
