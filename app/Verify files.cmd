@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
echo Checking the Omni files. This may take a few minutes.
"python_env\Scripts\python.exe" -I -B "app\docs\verify_package.py" full
if errorlevel 1 (
  echo Check failed. Extract a fresh copy of the complete Omni folder.
  pause
  exit /b 1
)
echo All listed files match the frozen build.
pause
