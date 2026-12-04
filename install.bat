@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "FVB_EXIT=%ERRORLEVEL%"
if /i not "%~1"=="-Unattended" pause
exit /b %FVB_EXIT%
