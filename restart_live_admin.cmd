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
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'run_live_admin' -or $_.CommandLine -match 'main\.py' -or $_.CommandLine -match 'local_pet' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
timeout /t 1 /nobreak >nul
if not exist data mkdir data
"C:\Users\LEGION\.workbuddy\binaries\python\versions\3.13.12\python.exe" -u run_live_admin.py
