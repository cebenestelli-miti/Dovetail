@echo off
rem Open Dovetail in your browser.
title Dovetail
cd /d "%~dp0"
set PYTHONUNBUFFERED=1
call "%~dp0ft.bat" ui
pause
