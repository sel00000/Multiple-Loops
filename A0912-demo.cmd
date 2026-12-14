@echo off
setlocal
wsl.exe --distribution Ubuntu --cd "%~dp0." --exec bash scripts/demo.sh both
if errorlevel 1 (
  echo Demo failed. See README.md and the message above.
  pause
  exit /b 1
)
