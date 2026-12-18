@echo off
rem seadrone env launcher - ASCII only + CRLF on purpose (cmd reads .cmd with OEM codepage).
rem Put this file in the repo root. It activates the conda env and keeps the window open.
setlocal

if "%CONDA_ROOT%"=="" set "CONDA_ROOT=E:\miniconda"

if not exist "%CONDA_ROOT%\Scripts\activate.bat" (
    if exist "E:\threesave\miniconda\Scripts\activate.bat" set "CONDA_ROOT=E:\threesave\miniconda"
)

if not exist "%CONDA_ROOT%\Scripts\activate.bat" (
    echo [ERROR] not found: %CONDA_ROOT%\Scripts\activate.bat
    echo Set CONDA_ROOT to your Miniconda install dir, e.g.:
    echo    set "CONDA_ROOT=C:\Users\you\miniconda3"
    pause
    exit /b 1
)

cd /d "%~dp0"
if not exist "configs\data.yaml" (
    echo [ERROR] configs\data.yaml not found. Run this file from the repo root.
    pause
    exit /b 1
)

call "%CONDA_ROOT%\Scripts\activate.bat" "%CONDA_ROOT%"
call conda activate seadrone

title seadrone env - %CD%
echo.
echo  env activated. expect prompt like: (seadrone) %CD%
echo  check: python -V     should print Python 3.11.x
echo         yolo version   should print 8.4.x
echo.
cmd /k
endlocal
