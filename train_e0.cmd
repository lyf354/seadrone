@echo off
rem E0 training launcher - ASCII only + CRLF (cmd reads .cmd with OEM codepage).
rem Calls the env python directly, so it does NOT depend on conda activation,
rem PATH, or a "yolo" command existing.
setlocal

if "%CONDA_ROOT%"=="" set "CONDA_ROOT=E:\threesave\miniconda"
set "PY=%CONDA_ROOT%\envs\seadrone\python.exe"

if not exist "%PY%" (
    echo [ERROR] python.exe not found: %PY%
    echo Set CONDA_ROOT to your Miniconda install dir, then retry.
    pause
    exit /b 1
)

cd /d "%~dp0"

echo.
echo ============================================================
echo  E0 training: 60 epochs / imgsz=640 / batch=8 / seed=0
echo  about 3 hours. do not close this window.
echo  python: %PY%
echo  output: %CD%\runs\train\e0_seed0
echo ============================================================
echo.

"%PY%" "%~dp0scripts\yolo_cli.py" detect train data=configs/data.yaml model=yolov8n.pt imgsz=640 epochs=60 batch=8 seed=0 optimizer=SGD lr0=0.01 patience=15 amp=True workers=2 project=%CD%\runs\train name=e0_seed0

echo.
echo ============================================================
echo  finished. next: eval_e0.cmd
echo ============================================================
pause
endlocal
