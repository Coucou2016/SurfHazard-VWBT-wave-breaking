# Download ERA5 monthly grids: site E months 1-3 first, then A-F for Jan 2024.
$ErrorActionPreference = 'Continue'
$root = 'I:\Projects\20260522-Video-dataset-wave-breaking'
$py = 'D:\miniforge3\envs\vwbt-case\python.exe'
$log = Join-Path $root 'outputs\era5_monthly_download.log'
Set-Location $root
$env:TEMP = 'C:\Users\Administrator\AppData\Local\Temp'
$env:TMP = $env:TEMP
$env:PYTHONUNBUFFERED = '1'

function Run-One($site, $year, $month) {
    $msg = "[$(Get-Date -Format o)] START site=$site $year-$month"
    $msg | Tee-Object -FilePath $log -Append
    & $py -u scripts/download/download_era5_monthly.py --site $site --year $year --month $month 2>&1 |
        Tee-Object -FilePath $log -Append
    "[$(Get-Date -Format o)] END site=$site exit=$LASTEXITCODE" | Tee-Object -FilePath $log -Append
}

# Site E useful period (Jan already on disk -> skip)
foreach ($m in 1,2,3) { Run-One 'E' '2024' $m }
# Expand A-F for January 2024
foreach ($s in @('A','B','C','D','E','F')) { Run-One $s '2024' 1 }
"[$(Get-Date -Format o)] ALL DONE" | Tee-Object -FilePath $log -Append
