@echo off
rem Double-click to set up or check DH-Tracker after installing Miniconda.
setlocal EnableExtensions DisableDelayedExpansion
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
set "rc=%ERRORLEVEL%"
pause
exit /b %rc%
