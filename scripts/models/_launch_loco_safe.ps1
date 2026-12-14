$ErrorActionPreference = "Continue"
$root = "I:\Projects\20260522-Video-dataset-wave-breaking"
$py = "D:\miniforge3\envs\force-prompting\python.exe"
$script = "scripts\models\train_crnn_physics_loco.py"
$innov = Join-Path $root "outputs\innovation"
$ndjson = Join-Path $innov "physics_loco_compare_7cam_5ep_v2.ndjson"
$drvLog = Join-Path $innov "physics_loco_compare_v2_safe_driver.log"
$cameraList = @("currituck","horace","huangcuo","jennette","oakisland","tmmc","xishawan")
$batchSize = 8
$epochs = 3

Set-Location $root
"[safe-driver2] === start $(Get-Date -Format o) batch=$batchSize epochs=$epochs ===" | Out-File $drvLog -Append -Encoding utf8

function Get-DoneCameras {
  if (-not (Test-Path $ndjson)) { return @() }
  $cams = @()
  foreach ($line in Get-Content $ndjson) {
    if ($line.Trim()) { try { $cams += (($line | ConvertFrom-Json).held_out_camera) } catch {} }
  }
  return ($cams | Select-Object -Unique)
}

function Start-ViaSchtasks([string]$cmdFile, [string]$tag) {
  $task = "SurfHazard_LOCO_$tag"
  schtasks /Delete /TN $task /F 2>$null | Out-Null
  $tr = "cmd.exe /c `"$cmdFile`""
  schtasks /Create /TN $task /TR $tr /SC ONCE /ST 23:59 /F /RL HIGHEST /IT | Out-Null
  schtasks /Run /TN $task | Out-Null
  Start-Sleep -Seconds 3
  return $task
}

foreach ($cam in $cameraList) {
  if ((Get-DoneCameras) -contains $cam) {
    "[safe-driver2] skip $cam" | Out-File $drvLog -Append -Encoding utf8
    continue
  }
  $camLog = Join-Path $innov "physics_loco_compare_v2_$cam.log"
  $camErr = Join-Path $innov "physics_loco_compare_v2_$cam.err"
  $camOut = Join-Path $innov "physics_loco_$cam.json"
  $camCmd = Join-Path $innov "_run_loco_$cam.cmd"
  Remove-Item $camOut,$camLog,$camErr -Force -EA SilentlyContinue
  @"
@echo off
cd /d "$root"
set PYTHONUNBUFFERED=1
set TEMP=C:\Users\Administrator\AppData\Local\Temp
set TMP=%TEMP%
"$py" -u $script --compare --epochs $epochs --seed 42 --batch-size $batchSize --held-out $cam > "$camLog" 2> "$camErr"
echo EXITCODE=%ERRORLEVEL%>> "$camLog"
"@ | Set-Content $camCmd -Encoding ASCII

  "[safe-driver2] launch $cam via schtasks $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
  $task = Start-ViaSchtasks $camCmd $cam

  $deadline = (Get-Date).AddMinutes(75)
  $ok = $false
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 30
    if (Test-Path $camOut) { $ok = $true; break }
    $alive = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -EA SilentlyContinue |
      Where-Object { $_.CommandLine -match "train_crnn_physics_loco" })
    $tail = ""
    if (Test-Path $camLog) { $tail = (Get-Content $camLog -Tail 1 -EA SilentlyContinue) }
    if ((-not $alive) -and $tail -match "EXITCODE=") { break }
    # do NOT treat mid-run absence as death unless EXITCODE present or 2 min with no growth
  }

  schtasks /Delete /TN $task /F 2>$null | Out-Null

  if ($ok -and (Test-Path $camOut)) {
    try {
      $payload = Get-Content $camOut -Raw | ConvertFrom-Json
      foreach ($rec in $payload.results) {
        ($rec | ConvertTo-Json -Compress) | Out-File $ndjson -Append -Encoding utf8
      }
      "[safe-driver2] $cam SUCCESS n=$($payload.results.Count) $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
    } catch {
      "[safe-driver2] $cam parse fail $_" | Out-File $drvLog -Append -Encoding utf8
    }
  } else {
    "[safe-driver2] $cam FAILED/incomplete $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
    Get-Content $camLog -Tail 20 -EA SilentlyContinue | Out-File $drvLog -Append -Encoding utf8
    Get-Content $camErr -Tail 20 -EA SilentlyContinue | Out-File $drvLog -Append -Encoding utf8
  }
}

if (Test-Path $ndjson) {
  $recs = @()
  foreach ($line in Get-Content $ndjson) { if ($line.Trim()) { $recs += ($line | ConvertFrom-Json) } }
  $bundle = [ordered]@{
    collected_at = (Get-Date).ToString("o")
    n_records = $recs.Count
    cameras_done = @($recs | ForEach-Object { $_.held_out_camera } | Select-Object -Unique)
    batch_size = $batchSize
    epochs = $epochs
    results = $recs
  }
  $bundle | ConvertTo-Json -Depth 6 | Out-File (Join-Path $innov "physics_loco_compare_incremental.json") -Encoding utf8
}
"[safe-driver2] === END $(Get-Date -Format o) ===" | Out-File $drvLog -Append -Encoding utf8
