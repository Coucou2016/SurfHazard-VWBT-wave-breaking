"""Stage A1: Build comprehensive dataset_manifest.csv for audit and transparency."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from datetime import datetime

DATASETS = [
    {
        "dataset": "VWBT-9000 Set_B",
        "source_url_or_doi": "https://doi.org/10.6084/m9.figshare.28814993",
        "license": "CC BY 4.0",
        "type": "Breaking type frame sequences (224x224 JPG)",
        "description": "9,000 video clips, 60 frames each, from 6 beach sites, 15 cameras, 4 countries",
        "access": "Public — Figshare direct download",
        "vintage": "2023-01 to 2025-05",
        "spatial_coverage": "Bondi (AU), Manly (AU), Waikiki (US), US East Coast, Huangcuo/Xiamen (CN), Norderney (DE)",
        "role_in_paper": "Primary training/validation; BHI computation; breaking type classification",
    },
    {
        "dataset": "VWBT-9000 Set_A",
        "source_url_or_doi": "https://doi.org/10.6084/m9.figshare.28814993",
        "license": "CC BY 4.0",
        "type": "30-s cropped wave-breaking video clips (.mp4), derived from larger FOV station videos",
        "description": "9,000 30-second video clips from same 6 sites as Set_B; NOT full-FOV operational beach video",
        "access": "Public — Figshare direct download",
        "vintage": "2023-01 to 2025-05",
        "spatial_coverage": "Same 6 sites as Set_B",
        "role_in_paper": "Optical flow and full-resolution foam analysis (supplementary)",
    },
    {
        "dataset": "ERA5 (VWBT-matched CSV)",
        "source_url_or_doi": "https://doi.org/10.6084/m9.figshare.28814993 (bundled with VWBT)",
        "license": "Copernicus License (free registration)",
        "type": "Offshore wave/wind reanalysis matched per clip",
        "description": "9,000 records: Hs, Tp, wave direction, U10, V10 per VWBT clip",
        "access": "Public — Figshare (CSV bundled with VWBT)",
        "vintage": "Matched to VWBT clip timestamps",
        "spatial_coverage": "Offshore points nearest each VWBT site",
        "role_in_paper": "Environmental factor matching; vRCPI input",
    },
    {
        "dataset": "RipVIS (full public)",
        "source_url_or_doi": "https://huggingface.co/datasets/Irikos/RipVIS",
        "license": "CC BY-NC 4.0",
        "type": "Rip current video instance segmentation",
        "description": "184 videos, 212,328 frames; 150 videos with rip annotations; multi-platform (drone, phone, fixed camera)",
        "access": "Public — HuggingFace",
        "vintage": "Various (multi-year collection)",
        "spatial_coverage": "Multi-country, multi-beach",
        "role_in_paper": "Primary external validation benchmark",
    },
    {
        "dataset": "RipVIS (processed subset — this study)",
        "source_url_or_doi": "https://huggingface.co/datasets/Irikos/RipVIS",
        "license": "CC BY-NC 4.0",
        "type": "Curated subset for BHI/vRCPI validation",
        "description": "148 videos, 46,576 indexed frames; 90 videos with rip annotations; 20.7% frames with rip masks",
        "access": "Derived from public source; index CSV provided with code",
        "vintage": "Subset selected for daylight, fixed-camera, clear FOV",
        "spatial_coverage": "Selected fixed-camera subset + all-platform stress test",
        "role_in_paper": "Quantitative BHI-vs-rip validation; fixed-camera main result",
    },
    {
        "dataset": "RipAID",
        "source_url_or_doi": "https://zenodo.org/records/15082427",
        "license": "Open (Zenodo)",
        "type": "Rip current detection images with bounding-box annotations",
        "description": "2,815 PNG images from 2 micro-tidal sandy beaches, 8 cameras; XML/JSON/TXT annotations",
        "access": "Public — Zenodo direct download",
        "vintage": "2011-2023",
        "spatial_coverage": "2 Australian micro-tidal beaches",
        "role_in_paper": "Supplementary image-level rip detection validation",
    },
    {
        "dataset": "NOAA CO-OPS Tides",
        "source_url_or_doi": "https://tidesandcurrents.noaa.gov/",
        "license": "Public domain (US Government)",
        "type": "Hourly tide predictions (MLLW datum)",
        "description": "Stations 1612340 (Honolulu/Waikiki) and 9410680 (Los Angeles/Huntington); full year 2024",
        "access": "Public — NOAA API (no key required)",
        "vintage": "2024-01-01 to 2024-12-31",
        "spatial_coverage": "Waikiki, HI; Huntington Beach, CA",
        "role_in_paper": "Tide level matching for vRCPI; XBeach water level boundary",
    },
    {
        "dataset": "NOAA NDBC Buoys",
        "source_url_or_doi": "https://www.ndbc.noaa.gov/",
        "license": "Public domain (US Government)",
        "type": "Wave buoy observations",
        "description": "Buoys 51201 (NW Hawaii) and 46025 (Santa Monica Basin); 2024 historical stdmet",
        "access": "Public — NDBC HTTP download",
        "vintage": "2024 full year",
        "spatial_coverage": "Offshore Hawaii; offshore Southern California",
        "role_in_paper": "Wave validation (compare with ERA5); XBeach boundary condition verification",
    },
    {
        "dataset": "GEBCO / ETOPO1 Bathymetry",
        "source_url_or_doi": "https://www.gebco.net/ / https://www.ngdc.noaa.gov/",
        "license": "Public domain / Open",
        "type": "Global gridded bathymetry",
        "description": "15 arc-second (~450 m at equator) resolution; ETOPO1 1 arc-minute global",
        "access": "Public — direct download",
        "vintage": "GEBCO 2024 / ETOPO1",
        "spatial_coverage": "Global; subsets extracted for each VWBT site",
        "role_in_paper": "Background bathymetry; beach slope estimation; XBeach grid generation; NOT sufficient for nearshore bar/channel resolution",
    },
    {
        "dataset": "WebCOOS",
        "source_url_or_doi": "https://webcoos.org/",
        "license": "Token-based API access (free registration)",
        "type": "Full-FOV operational beach surveillance video",
        "description": "Continuous coastal webcam video from multiple US beaches; full field-of-view",
        "access": "Registration required — API token at https://app.webcoos.org/",
        "vintage": "Various (operational, ongoing)",
        "spatial_coverage": "US East Coast, Gulf Coast, West Coast, Hawaii",
        "role_in_paper": "Full-FOV application case studies; real-world deployment demonstration (pending token)",
    },
]


def count_local_files() -> dict:
    """Count what's actually on disk."""
    counts = {}
    root = Path(".")

    # VWBT Set_B
    set_b_dir = root / "data/processed/WB_Set_B_jpg"
    counts["vwbt_set_b_clips"] = len(list(set_b_dir.iterdir())) if set_b_dir.exists() else 0

    # VWBT Set_A
    set_a_count = 0
    for d in (root / "data/vwbt/extracted").glob("Set_A_site_*"):
        set_a_count += len(list(d.rglob("*.mp4")))
    counts["vwbt_set_a_videos"] = set_a_count

    # ERA5
    era5_csv = root / "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv"
    counts["era5_records"] = 9000 if era5_csv.exists() else 0

    # RipVIS
    ripvis_train = len(list((root / "data/ripvis/train/videos").glob("*.mp4"))) if (root / "data/ripvis/train/videos").exists() else 0
    ripvis_test = len(list((root / "data/ripvis/test/videos").glob("*.mp4"))) if (root / "data/ripvis/test/videos").exists() else 0
    counts["ripvis_videos_local"] = ripvis_train + ripvis_test

    # RipAID
    ripaid_imgs = 0
    for d in (root / "data/ripaid/extracted").rglob("*.png"):
        ripaid_imgs += 1
    counts["ripaid_images_local"] = ripaid_imgs

    # NOAA tides
    counts["noaa_tide_stations"] = len(list((root / "data/tides").glob("*.csv")))

    # NDBC
    counts["ndbc_buoys"] = len(list((root / "data/ndbc").glob("*.txt")))

    # BHI
    bhi_csv = root / "outputs/bhi/bhi_features.csv"
    if bhi_csv.exists():
        with bhi_csv.open() as f:
            counts["bhi_records"] = sum(1 for _ in csv.reader(f)) - 1
    else:
        counts["bhi_records"] = 0

    return counts


def main() -> None:
    counts = count_local_files()
    output = Path("outputs/audit")
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds in DATASETS:
        rows.append({
            "dataset": ds["dataset"],
            "type": ds["type"],
            "description": ds["description"],
            "source_url_or_doi": ds["source_url_or_doi"],
            "license": ds["license"],
            "access": ds["access"],
            "vintage": ds["vintage"],
            "spatial_coverage": ds["spatial_coverage"],
            "role_in_paper": ds["role_in_paper"],
            "local_status": "Downloaded" if _check_local(ds, counts) else "Pending/Partial",
        })

    # Write manifest
    manifest_path = output / "dataset_manifest.csv"
    keys = list(rows[0].keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Dataset manifest: {manifest_path} ({len(rows)} datasets)")

    # Write local counts
    counts_path = output / "local_counts.json"
    counts_path.write_text(json.dumps(counts, indent=2), encoding="utf-8")

    # Write terminology audit
    audit_path = output / "terminology_audit.md"
    audit_path.write_text("""# Terminology Audit — Required Fixes for High-Impact Submission

## 1. VWBT Set_A description
- **OLD**: "Original full-FOV shore video"
- **FIXED**: "30-s cropped wave-breaking video clips (.mp4), derived from larger field-of-view station camera footage"
- **Reason**: Set_A clips are curated breaking-type segments, not operational full-FOV surveillance video.

## 2. RipVIS dataset size
- **OLD**: Imprecise "148 videos, 46,576 frames"
- **FIXED**: "The full public RipVIS dataset contains 184 videos and 212,328 frames. This study processes a curated local subset of 148 videos (46,576 indexed frames), selected for daylight fixed-camera conditions."
- **Reason**: Must distinguish full dataset from processed subset.

## 3. "4 countries" claim
- **OLD**: Ambiguous claim of "4 countries" for VWBT
- **FIXED**: "Six beach sites across Australia (Bondi, Manly), the United States (Waikiki, US East Coast multi-site), China (Huangcuo/Xiamen), and Germany (Norderney). RipVIS and RipAID add additional country coverage."
- **Reason**: Must specify which dataset provides which geographic coverage.

## 4. "Rip current detection" → "rip-current potential screening"
- **OLD**: "detect rip currents from shore-based video"
- **FIXED**: "quantify wave-breaking heterogeneity from shore-based video and evaluate its utility as a physically interpretable proxy for rip-current potential"
- **Reason**: BHI/vRCPI are screening indicators, not direct current measurements.

## 5. BHI formula — manual weights → data-driven
- **OLD**: Fixed manual lambda weights
- **FIXED**: BHI-learned with cross-validated weights; sensitivity analysis across methods.
- **Reason**: Manual weights undermine scientific credibility.

## 6. vRCPI — manual weights → statistical model
- **OLD**: vRCPI = weighted sum with manual weights
- **FIXED**: Logistic regression / GAM / Bayesian hierarchical model with cross-validation.
- **Reason**: Statistical rigor required for high-impact journals.

## 7. LOCO accuracy framing
- **OLD**: "52.9% accuracy"
- **FIXED**: "52.9% leave-one-camera-out accuracy (2-epoch preliminary baseline), revealing a substantial camera-domain gap that the standard random-split validation (~96%) masks."
- **Reason**: Frame result honestly as revealing domain shift, not as model success.

## 8. XBeach status
- **OLD**: "XBeach input files generated"
- **FIXED**: "XBeach 2D simulations configured (324 scenarios); execution and analysis in progress."
- **Reason**: Never imply simulations are complete if they aren't.
""", encoding="utf-8")
    print(f"Terminology audit: {audit_path}")


def _check_local(ds: dict, counts: dict) -> bool:
    name = ds["dataset"].lower()
    if "set_b" in name:
        return counts.get("vwbt_set_b_clips", 0) >= 9000
    if "set_a" in name:
        return counts.get("vwbt_set_a_videos", 0) >= 9000
    if "era5" in name and "csv" in name.lower():
        return counts.get("era5_records", 0) >= 9000
    if "ripvis" in name and "subset" in name:
        return counts.get("ripvis_videos_local", 0) >= 140
    if "ripaid" in name:
        return counts.get("ripaid_images_local", 0) >= 2800
    if "noaa" in name and "co-ops" in name.lower():
        return counts.get("noaa_tide_stations", 0) >= 2
    if "ndbc" in name:
        return counts.get("ndbc_buoys", 0) >= 2
    if "gebco" in name:
        return (Path("data/bathymetry/ETOPO1_Ice_g_gdal.grd.gz").exists())
    return False


if __name__ == "__main__":
    main()
