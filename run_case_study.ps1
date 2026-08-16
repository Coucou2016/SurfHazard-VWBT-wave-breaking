# VWBT-9000 end-to-end case study runner (Windows PowerShell)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = "D:\miniforge3\envs\vwbt-case\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Conda env vwbt-case not found. Create with:"
    Write-Host "  conda create -n vwbt-case -y python=3.11 pip"
    Write-Host "  conda activate vwbt-case"
    Write-Host "  pip install -r requirements.txt"
    exit 1
}

Write-Host "[1/3] Flatten Set_B layout..."
& $Python scripts/prepare_set_b_flat.py

Write-Host "[2/3] Dataset inspection..."
& $Python scripts/inspect_dataset.py

Write-Host "[3/3] CRNN demo training (2 epochs)..."
& $Python scripts/train_crnn_demo.py

Write-Host "Done. See outputs/inspect and outputs/crnn_demo"
