@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
call fvb-env.bat
if errorlevel 1 goto missing_python
"%FVB_PYTHON%" -m fvoice.launcher %*
set "FVB_EXIT=%ERRORLEVEL%"
if "%FVB_EXIT%"=="0" exit /b 0
if not "%FVB_EXIT%"=="1" >&2 echo Festival Voice Builder could not start the local runtime. Run install.bat.
goto failed
:missing_python
>&2 echo Installation incomplete. The local Python runtime is missing. Run install.bat.
:failed
if "%~1"=="" pause
exit /b 1
