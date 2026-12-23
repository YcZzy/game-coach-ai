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
