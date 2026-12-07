@echo off
rem Run Dovetail. Full environment if installed, otherwise Lite.
cd /d "%~dp0"
set PYTHONUTF8=1
set HF_HUB_VERBOSITY=error
set TRANSFORMERS_VERBOSITY=error
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set "FTPY=%~dp0.venv\Scripts\python.exe"
if not exist "%FTPY%" set "FTPY=%~dp0.venv-lite\Scripts\python.exe"
"%FTPY%" -m footage_tool %*
