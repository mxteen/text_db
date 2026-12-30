@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

where uv >nul 2>nul
if errorlevel 1 goto :no_uv

if exist ".venv\Scripts\python.exe" goto :check_deps

echo [SETUP] Creating virtual environment .venv with uv...
uv venv --python 3.13 .venv
if errorlevel 1 goto :setup_failed

:check_deps
fc /b requirements.txt ".venv\.requirements.installed" >nul 2>nul
if not errorlevel 1 goto :run

echo [SETUP] Installing dependencies with uv...
uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto :setup_failed
copy /y requirements.txt ".venv\.requirements.installed" >nul

:run
echo [RUN] Starting Text Database System...
".venv\Scripts\python.exe" main.py %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Program exited with code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%

:no_uv
echo [ERROR] uv is not installed or not in PATH.
echo Install uv: https://docs.astral.sh/uv/getting-started/installation/
echo PowerShell: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 ^| iex"
pause
exit /b 1

:setup_failed
echo.
echo [ERROR] Failed to prepare the Python environment with uv.
pause
exit /b 1
