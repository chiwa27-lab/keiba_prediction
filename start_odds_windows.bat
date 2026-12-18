@echo off
rem Windows: double-click (or run from Task Scheduler) to save odds 30 minutes before each race today.
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo .venv was not found. Run start_web_windows.bat once first.
  pause
  exit /b 1
)
if not exist "data\nankan.sqlite" (
  echo data\nankan.sqlite was not found. Put the "data" folder next to this file.
  pause
  exit /b 1
)

echo Saving odds 30 minutes before each race today. Keep this window open until the last race.
".venv\Scripts\python.exe" -m nankan_keiba odds --minutes-before 30 %*
exit /b %errorlevel%
