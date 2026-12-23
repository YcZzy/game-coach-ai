@echo off
rem Restart Game Coach live mode with administrator privileges.
rem 1) Elevate via UAC if needed. 2) Stop the previous live-coach and pet processes.
rem 3) Start a fresh live coach (log: data\live_run.log).
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs -WindowStyle Hidden"
  exit /b
)
cd /d "%~dp0"
set "REPO_DIR=%~dp0"
powershell -NoProfile -Command "$repo=[regex]::Escape('%REPO_DIR%'.TrimEnd('\')); Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { ($_.CommandLine -match $repo) -and ($_.CommandLine -match 'run_live_admin\.py|local_pet\.py|main\.py\s+--mode\s+live') -or ($_.CommandLine -match 'run_live_admin\.py') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak >nul
if not exist data mkdir data
set "PY_EXE=%GAME_COACH_PYTHON%"
if not defined PY_EXE (
  for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY_EXE set "PY_EXE=%%P"
)
if not defined PY_EXE (
  for /f "delims=" %%P in ('where py 2^>nul') do if not defined PY_EXE set "PY_EXE=%%P"
)
if not defined PY_EXE (
  echo [ERR] Python not found. Please add Python to PATH or set GAME_COACH_PYTHON.
  exit /b 1
)
"%PY_EXE%" -u run_live_admin.py
