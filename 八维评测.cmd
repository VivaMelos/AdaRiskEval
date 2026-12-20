@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -X utf8 dashboard.py --port 8768 --open
) else (
  py -3.12 -B -X utf8 dashboard.py --port 8768 --open
)
if errorlevel 1 pause
