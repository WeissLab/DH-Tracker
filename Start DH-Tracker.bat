@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
set "rc=%ERRORLEVEL%"
if not "%rc%"=="0" pause
exit /b %rc%
