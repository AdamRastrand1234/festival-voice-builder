@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
call fvb-env.bat
if errorlevel 1 exit /b 1
"%FVB_PYTHON%" -m fvoice.launcher --stop
if errorlevel 1 (
  pause
  exit /b 1
)
echo Festival Voice Builder has stopped.
