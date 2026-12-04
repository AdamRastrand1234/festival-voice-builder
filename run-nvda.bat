@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
call fvb-env.bat
if errorlevel 1 goto missing
if not exist ".runtime\nvda\bin\nvda_noUIAccess.exe" goto missing
"%FVB_PYTHON%" -m fvoice.launcher --prewarm-nvda
start "" ".runtime\nvda\bin\nvda_noUIAccess.exe" --no-sr-flag --config-path "%FVB_ROOT%.runtime\nvda\userConfig" --log-file "%FVB_ROOT%.runtime\nvda\nvda.log"
exit /b 0
:missing
echo Run install.bat to prepare the portable copy of NVDA.
pause
exit /b 1
