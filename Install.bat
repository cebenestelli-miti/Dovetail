@echo off
rem First-time setup: Python, FFmpeg and Dovetail (Lite). Safe to run again.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -Mode lite
pause
