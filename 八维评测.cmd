@echo off
setlocal
cd /d "%~dp0" || exit /b 1
call "%~dp0run.bat" web
if errorlevel 1 pause
