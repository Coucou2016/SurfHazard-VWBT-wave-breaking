# Survivor LOCO driver (stratified-cap retrain): mid-epoch ckpt + schtasks relaunch.
#
# Post-integrity fix: uses stratified cap_fold_lists() + run-tag surv_strat.
# Old run-tag `surv` remains historical (prefix-cap, citation-unsafe).
#
# Kill diagnosis (physics_loco_kill_diagnosis.md): full folds die ~2 min mid-epoch
# with EXITCODE=-1 even under schtasks. Mitigation = weight checkpoints every N
# batches + auto-relaunch until both video_only and fusion arms are complete.
#
# Practical overnight budget:
#   epochs=3  max-train=2048  max-valid=256  batch-size=8  ckpt-every=64
#
# Progress checks:
#   Get-Content outputs\innovation\physics_loco_surv_strat_driver.log -Tail 40
#   Get-ChildItem outputs\innovation\loco_ckpts\surv_strat
#   Get-Content outputs\innovation\physics_loco_surv_strat_*.json
#   Get-Content outputs\innovation\physics_loco_surv_strat_incremental.json

$ErrorActionPreference = 'Continue'
$root = 'I:\Projects\20260522-Video-dataset-wave-breaking'
# vwbt-case has CPU-only torch and blocks (blocked_no_cuda); force-prompting has CUDA.
$py = 'D:\miniforge3\envs\force-prompting\python.exe'
$scriptRel = 'scripts\models\train_crnn_physics_loco.py'
$innov = Join-Path $root 'outputs\innovation'
$runTag = 'surv_strat'
$ndjson = Join-Path $innov "physics_loco_${runTag}.ndjson"
$incJson = Join-Path $innov "physics_loco_${runTag}_incremental.json"
$drvLog = Join-Path $innov "physics_loco_${runTag}_driver.log"
$lockFile = Join-Path $innov "physics_loco_${runTag}_driver.lock"
$cameraList = @('currituck','horace','huangcuo','jennette','oakisland','tmmc','xishawan')
$epochs = 3
$maxTrain = 2048
$maxValid = 256
$batchSize = 8
$ckptEvery = 64
$taskName = 'SurfHazard_LOCO_SURV_STRAT'
$perCamMinutes = 45   # wall budget per launch attempt before relaunch
$maxAttemptsPerCam = 40

Set-Location $root
New-Item -ItemType Directory -Force -Path $root\.tmp | Out-Null
$env:TEMP = Join-Path $root '.tmp'
$env:TMP = Join-Path $root '.tmp'
New-Item -ItemType Directory -Force -Path (Join-Path $innov "loco_ckpts\$runTag") | Out-Null

if (Test-Path $lockFile) {
    $old = Get-Content $lockFile -ErrorAction SilentlyContinue
    if ($old) {
        $alive = Get-Process -Id ([int]$old) -ErrorAction SilentlyContinue
        if ($alive -and $alive.Id -ne $PID) {
            "[driver] another surv_strat driver alive pid=$old; exit $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
            exit 0
        }
    }
}
$PID | Out-File $lockFile -Encoding ascii
"[driver] === SURV_STRAT start pid=$PID $(Get-Date -Format o) ep=$epochs max_train=$maxTrain max_valid=$maxValid ===" | Out-File $drvLog -Append -Encoding utf8

function Get-DoneCameras {
    if (-not (Test-Path $ndjson)) { return @() }
    $cams = @()
    foreach ($line in Get-Content $ndjson) {
        if ($line.Trim()) { try { $cams += (($line | ConvertFrom-Json).held_out_camera) } catch {} }
    }
    return ($cams | Select-Object -Unique)
}

function Test-CamComplete([string]$camOut) {
    if (-not (Test-Path $camOut)) { return $false }
    try {
        $payload = Get-Content $camOut -Raw | ConvertFrom-Json
        # Both arms present is enough (final partial=false write may be lost to a kill).
        $hasVo = @($payload.results | Where-Object { $_.video_only -eq $true }).Count -ge 1
        $hasFu = @($payload.results | Where-Object { -not $_.video_only }).Count -ge 1
        $epOk = @($payload.results | Where-Object { [int]$_.epochs -eq $epochs }).Count -ge 2
        return ($hasVo -and $hasFu -and $epOk)
    } catch {
        return $false
    }
}

function Get-TrainerPids {
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and ($_.CommandLine -like '*train_crnn_physics_loco.py*') -and ($_.CommandLine -like "*$runTag*") }
    return @($procs | ForEach-Object { $_.ProcessId })
}

function Stop-OldTrainerTasks {
    schtasks /Delete /TN $taskName /F 2>$null | Out-Null
}

function Start-DetachedTrainer([string]$cam, [string]$camLog, [string]$camErr, [string]$cmdPath) {
    $argLine = @(
        '-u', $scriptRel,
        '--compare',
        '--epochs', "$epochs",
        '--seed', '42',
        '--batch-size', "$batchSize",
        '--max-train', "$maxTrain",
        '--max-valid', "$maxValid",
        '--held-out', $cam,
        '--run-tag', $runTag,
        '--ckpt-every', "$ckptEvery"
    ) -join ' '
    @"
@echo off
cd /d "$root"
set PYTHONUNBUFFERED=1
set TEMP=$root\.tmp
set TMP=$root\.tmp
echo === SURV_STRAT $cam start %DATE% %TIME% ===>> "$camLog"
"$py" $argLine >> "$camLog" 2>> "$camErr"
echo EXITCODE=%ERRORLEVEL%>> "$camLog"
echo === SURV_STRAT $cam end %DATE% %TIME% ===>> "$camLog"
"@ | Set-Content -Path $cmdPath -Encoding ASCII

    Stop-OldTrainerTasks
    # Prefer Scheduled Task (outside Cursor job object). Fallback: hidden Start-Process.
    $create = schtasks /Create /TN $taskName /TR "cmd.exe /c `"$cmdPath`"" /SC ONCE /ST 00:00 /F /RL LIMITED 2>&1
    "[driver] schtasks create $cam : $create" | Out-File $drvLog -Append -Encoding utf8
    $run = schtasks /Run /TN $taskName 2>&1
    "[driver] schtasks run $cam : $run" | Out-File $drvLog -Append -Encoding utf8
    Start-Sleep -Seconds 6
    if (-not (Get-TrainerPids)) {
        "[driver] schtasks did not spawn python; fallback Start-Process Hidden $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
        Start-Process -FilePath 'cmd.exe' -ArgumentList "/c `"$cmdPath`"" -WorkingDirectory $root -WindowStyle Hidden
        Start-Sleep -Seconds 6
    }
}

foreach ($cam in $cameraList) {
    if ((Get-DoneCameras) -contains $cam) {
        "[driver] skip $cam (already harvested)" | Out-File $drvLog -Append -Encoding utf8
        continue
    }
    $camLog = Join-Path $innov "physics_loco_${runTag}_$cam.log"
    $camErr = Join-Path $innov "physics_loco_${runTag}_$cam.err"
    $camOut = Join-Path $innov "physics_loco_${runTag}_$cam.json"
    $cmdPath = Join-Path $innov "_run_${runTag}_$cam.cmd"

    if (Test-CamComplete $camOut) {
        "[driver] $cam already complete on disk; harvesting" | Out-File $drvLog -Append -Encoding utf8
    } else {
        $attempt = 0
        $ok = $false
        while ($attempt -lt $maxAttemptsPerCam -and -not $ok) {
            $attempt++
            $pids = Get-TrainerPids
            if ($pids.Count -eq 0) {
                "[driver] launch $cam attempt=$attempt $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
                if (-not (Test-Path $camLog)) { '' | Out-File $camLog -Encoding utf8 }
                if (-not (Test-Path $camErr)) { '' | Out-File $camErr -Encoding utf8 }
                Start-DetachedTrainer $cam $camLog $camErr $cmdPath
            } else {
                "[driver] trainer already alive pids=$($pids -join ',') for $cam; waiting" | Out-File $drvLog -Append -Encoding utf8
            }

            $deadline = (Get-Date).AddMinutes($perCamMinutes)
            while ((Get-Date) -lt $deadline) {
                Start-Sleep -Seconds 15
                if (Test-CamComplete $camOut) { $ok = $true; break }
                if (-not (Get-TrainerPids)) {
                    if (Test-CamComplete $camOut) { $ok = $true }
                    else {
                        "[driver] $cam exited early (will resume via ckpt) attempt=$attempt $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
                    }
                    break
                }
            }
            if ($ok) { break }
            # Soft kill stale trainer so next attempt can resume from ckpt
            foreach ($pid in (Get-TrainerPids)) {
                try { Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue } catch {}
            }
            Stop-OldTrainerTasks
        }
        if (-not $ok) {
            "[driver] $cam NOT complete after $attempt attempts; stop driver $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
            break
        }
    }

    if (Test-Path $camOut) {
        try {
            $payload = Get-Content $camOut -Raw | ConvertFrom-Json
            foreach ($rec in $payload.results) {
                ($rec | ConvertTo-Json -Compress) | Out-File $ndjson -Append -Encoding utf8
            }
            "[driver] $cam SUCCESS, harvested $($payload.results.Count) records $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
        } catch {
            "[driver] $cam json parse FAILED: $_" | Out-File $drvLog -Append -Encoding utf8
            break
        }
    }
}

if (Test-Path $ndjson) {
    $recs = @()
    foreach ($line in Get-Content $ndjson) { if ($line.Trim()) { $recs += ($line | ConvertFrom-Json) } }
    $bundle = [ordered]@{
        collected_at = (Get-Date).ToString('o')
        n_records = $recs.Count
        cameras_done = @($recs | ForEach-Object { $_.held_out_camera } | Select-Object -Unique)
        budget = @{ epochs = $epochs; max_train = $maxTrain; max_valid = $maxValid; batch_size = $batchSize; run_tag = $runTag }
        results = $recs
    }
    $bundle | ConvertTo-Json -Depth 6 | Out-File $incJson -Encoding utf8
    "[driver] consolidated $($recs.Count) records $(Get-Date -Format o)" | Out-File $drvLog -Append -Encoding utf8
}

Stop-OldTrainerTasks
Remove-Item $lockFile -Force -ErrorAction SilentlyContinue
"[driver] === SURV_STRAT END $(Get-Date -Format o) ===" | Out-File $drvLog -Append -Encoding utf8
