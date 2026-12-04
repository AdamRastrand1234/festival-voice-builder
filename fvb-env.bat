@echo off
set "FVB_ROOT=%~dp0"
set "FVB_PYTHON_HOME=%FVB_ROOT%.runtime\python\cpython-3.11.17-windows-x86_64-none"
set "FVB_PYTHON=%FVB_PYTHON_HOME%\python.exe"
set "FVB_DATA=%FVB_ROOT%data"
set "PYTHONPATH=%FVB_ROOT%.runtime\python-packages"
set "PYTHONNOUSERSITE=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "HF_HOME=%FVB_ROOT%.runtime\huggingface"
set "TORCH_HOME=%FVB_ROOT%.runtime\torch-cache"
set "CUDA_CACHE_PATH=%FVB_ROOT%.runtime\cuda-cache"
set "TMP=%FVB_ROOT%.runtime\tmp"
set "TEMP=%TMP%"
set "FVB_NVDA_CONNECTION=%FVB_ROOT%.runtime\nvda\connection.json"
if not exist "%FVB_PYTHON%" exit /b 1
if not exist "%FVB_PYTHON_HOME%\python311.dll" exit /b 1
if not exist "%FVB_PYTHON_HOME%\Lib\encodings\__init__.py" exit /b 1
if not exist "%TMP%" mkdir "%TMP%"
exit /b 0
