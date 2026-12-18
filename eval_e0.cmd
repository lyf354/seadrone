@echo off
rem E0 evaluation launcher - ASCII only + CRLF.
rem Calls the env python directly; no conda activation or "yolo" needed.
rem It auto-detects the newest runs\train\e0_seed0* folder, so a "-2"/"-3" suffix
rem from repeated launches will not break it.
setlocal

if "%CONDA_ROOT%"=="" set "CONDA_ROOT=E:\threesave\miniconda"
set "PY=%CONDA_ROOT%\envs\seadrone\python.exe"

if not exist "%PY%" (
    echo [ERROR] python.exe not found: %PY%
    pause
    exit /b 1
)

cd /d "%~dp0"

set "RUN_DIR="
for /f "delims=" %%d in ('dir /b /ad /o-d "runs\train\e0_seed0*" 2^>nul') do (
    if not defined RUN_DIR set "RUN_DIR=runs\train\%%d"
)

if not defined RUN_DIR (
    echo [ERROR] no runs\train\e0_seed0* folder found. Run the training first.
    pause
    exit /b 1
)

if not exist "%RUN_DIR%\weights\best.pt" (
    echo [ERROR] %RUN_DIR%\weights\best.pt not found. Training may still be running.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  E0 eval: whole image, imgsz=640, COCO metrics via pycocotools
echo  weights: %RUN_DIR%\weights\best.pt
echo  output : results\E0
echo ============================================================
echo.

"%PY%" "%~dp0scripts\evaluate.py" --weights "%RUN_DIR%\weights\best.pt" --out results\E0 --imgsz 640 --conf 0.25

echo.
echo ============================================================
echo  done. copy AP / AP50 / APs / APm / APl into results\experiments.csv
echo ============================================================
pause
endlocal
