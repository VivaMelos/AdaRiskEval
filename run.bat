@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if defined COURSE_PYTHON (
  "%COURSE_PYTHON%" -B -X utf8 main.py %*
) else if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -B -X utf8 main.py %*
) else (
  where py >nul 2>&1
  if errorlevel 1 (
    python -B -X utf8 main.py %*
  ) else (
    py -3.12 -B -X utf8 main.py %*
  )
)
set "rc=%errorlevel%"
if "%~1"=="" if not defined COURSE_NONINTERACTIVE pause
exit /b %rc%
