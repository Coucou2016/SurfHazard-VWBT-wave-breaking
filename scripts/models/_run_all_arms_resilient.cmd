@echo off
REM Self-restarting chunked runner for the matched 5-epoch video-only vs fusion ablation.
REM
REM The host kills any python training process once its working set crosses the
REM job-object memory cap (GPU compute alone is fine; data loading grows RSS).
REM So each arm is trained in memory-bounded chunks: the trainer runs --max-batches
REM steps, checkpoints model+optimizer+RNG, and exits cleanly; this wrapper restarts
REM it until the arm reports DONE (record appended to the NDJSON). Existing
REM checkpoints are reused, so re-running this file always resumes, never restarts.
REM
REM Determinism: --seed 42 + per-chunk RNG checkpoint reproduces the uninterrupted
REM trajectory (currituck video_only reproduced 0.6369 across independent runs).

setlocal EnableDelayedExpansion
set ROOT=I:\Projects\20260522-Video-dataset-wave-breaking
set PY=D:\miniforge3\envs\force-prompting\python.exe
set SCRIPT=%ROOT%\scripts\models\_train_one_arm_resilient.py
set NDJSON=%ROOT%\outputs\innovation\physics_loco_compare_7cam_5ep_v2.ndjson
set RUNDIR=%ROOT%\outputs\innovation
set LOG=%RUNDIR%\_resilient_runner.log
set MAXB=350
if not exist "%NDJSON%" type nul > "%NDJSON%"

echo [%date% %time%] ===== runner start ===== >> "%LOG%"

for %%C in (currituck horace huangcuo jennette oakisland tmmc xishawan) do (
  for %%A in (video fusion) do (
    call :DO_ARM %%C %%A
  )
)
echo [%date% %time%] ===== runner END ===== >> "%LOG%"
goto :EOF

:DO_ARM
set CAM=%~1
set ARM=%~2
if "%ARM%"=="video" (set VOF=true) else (set VOF=false)
set ARMLOG=%RUNDIR%\_resilient_%CAM%_%ARM%.log
:ARM_LOOP
findstr /C:"\"held_out_camera\": \"%CAM%\"" "%NDJSON%" | findstr /C:"\"video_only\": %VOF%" >nul 2>&1
if %errorlevel%==0 (
  echo [%date% %time%] DONE %CAM% %ARM% >> "%LOG%"
  goto :EOF
)
echo [%date% %time%] chunk %CAM% %ARM% >> "%LOG%"
"%PY%" -u "%SCRIPT%" --held-out %CAM% --arm %ARM% --epochs 5 --seed 42 >> "%ARMLOG%" 2>&1
timeout /t 3 /nobreak >nul
goto :ARM_LOOP
