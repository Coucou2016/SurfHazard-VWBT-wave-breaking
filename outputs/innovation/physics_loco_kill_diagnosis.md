# Physics LOCO v2 kill diagnosis (2026-12-14)

## Symptom
Full-fold `--compare --epochs 3..5` trainers die mid-first-epoch with `EXITCODE=-1`, empty `.err`, no Python traceback.
Observed across: agent-attached python, WMI `Win32_Process.Create`, and `schtasks` launches.

## Ruled out
- GPU OOM: utilization ~5 GB / 24 GB
- Host RAM: ~80 GB free / 128 GB
- Pure Cursor job-object theory: kill persists outside agent tree

## Working mitigation
1. **Mini**: `--batch-size 8 --max-train 512 --max-valid 128 --epochs 2` completes (7/7 cameras).
2. **Survivor (2026-12-14 evening)**: mid-epoch weight checkpoints + schtasks relaunch
   - `--run-tag surv --epochs 3 --max-train 2048 --max-valid 256 --batch-size 8 --ckpt-every 64`
   - Driver: `scripts/models/_run_compare_survivor.ps1` (task `SurfHazard_LOCO_SURVIVOR_DRV`)
   - Currituck video_only arm completed under this budget; fusion in progress with live `.pt` ckpts

Smoke (`--smoke`) CUDA and CPU both OK.

## Artifacts
- Mini: `outputs/innovation/physics_loco_mini_metrics.json`, `physics_loco_mini_*.json`
- Survivor: `physics_loco_surv_*.json`, `loco_ckpts/surv/`, `physics_loco_survivor_driver.log`
- Logs: `physics_loco_mini.log`, `physics_loco_compare_v2_safe_driver.log`

## Progress checks
```powershell
cd I:\Projects\20260522-Video-dataset-wave-breaking
Get-Content outputs\innovation\physics_loco_survivor_driver.log -Tail 40
Get-Content outputs\innovation\physics_loco_surv_currituck.log -Tail 30
Get-ChildItem outputs\innovation\loco_ckpts\surv
Get-Content outputs\innovation\physics_loco_survivor_incremental.json
Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'train_crnn_physics_loco|survivor' }
```

## Next
- Let survivor finish 7 cameras overnight; consolidate `physics_loco_survivor_incremental.json`
- If kills return on later cameras, driver auto-relaunches from `.pt` ckpts (up to 40 attempts/cam)
- Full uncapped 5ep still blocked until external killer identified
