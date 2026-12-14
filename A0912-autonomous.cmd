@echo off
setlocal
wsl.exe --distribution Ubuntu --cd "%~dp0." --exec bash scripts/autonomous_demo.sh %1 %2
if errorlevel 1 (
  echo Simulation stopped. See AUTONOMY.md.
  pause
  exit /b 1
)
