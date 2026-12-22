@echo off
rem Launch Game Coach live mode with administrator privileges.
rem The game (MSango.bin) runs elevated, and Windows UIPI blocks a non-elevated
rem process from reading the F8 push-to-talk key while the game is in the foreground.
rem Double-click this file (or right-click -> Run as administrator); log goes to data\live_run.log.
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs -WindowStyle Hidden"
  exit /b
)
cd /d "%~dp0"
if not exist data mkdir data
"C:\Users\LEGION\.workbuddy\binaries\python\versions\3.13.12\python.exe" -u run_live_admin.py
