# SurfHazard 一键流水线 (PowerShell)
param(
    [switch]$DownloadOnly,
    [switch]$BHIOnly,
    [switch]$SkipLarge
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== SurfHazard Pipeline ===" -ForegroundColor Cyan

# Phase 1: VWBT metadata + ERA5 CSV
Write-Host "[1/6] VWBT Figshare list + ERA5 CSV..."
python scripts/download/list_figshare_vwbt.py
if (-not $SkipLarge) {
    python scripts/download/download_vwbt.py --era5
}
python scripts/download/build_vwbt_master_metadata.py

if ($BHIOnly) {
    Write-Host "[BHI] Computing BHI..."
    python scripts/features/compute_bhi.py
    exit 0
}

if ($DownloadOnly) {
    Write-Host "Download-only mode."
    if (-not $SkipLarge) {
        python scripts/download/download_vwbt.py --all-set-b
        python scripts/download/download_ripaid.py --readme-only
    }
    python scripts/download/download_noaa_tides.py
    python scripts/download/download_ndbc.py
    python scripts/download/download_webcoos.py --list-only
    exit 0
}

# Phase 2-5: Additional downloads
Write-Host "[2/6] NOAA tides + NDBC..."
python scripts/download/download_noaa_tides.py
python scripts/download/download_ndbc.py

Write-Host "[3/6] WebCOOS client clone..."
python scripts/download/download_webcoos.py --list-only

Write-Host "[4/6] BHI computation..."
python scripts/features/compute_bhi.py

Write-Host "[5/6] Cross-dataset validation stub..."
python scripts/analysis/cross_dataset_validation.py

Write-Host "[6/6] XBeach templates..."
python scripts/simulation/setup_xbeach.py

Write-Host "Done. See outputs/ and README_SURFHAZARD.md"
