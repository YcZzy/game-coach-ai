@echo off
rem Restart Game Coach live mode with administrator privileges.
rem 1) Elevate via UAC if needed. 2) Stop the previous live-coach and pet processes.
rem 3) Pick a Python with the vision deps (see run_live_admin.cmd) and start a fresh live coach.
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs -WindowStyle Hidden"
  exit /b
)
cd /d "%~dp0"
set "REPO_DIR=%~dp0"
powershell -NoProfile -Command "$repo=[regex]::Escape('%REPO_DIR%'.TrimEnd('\')); Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { ($_.CommandLine -match $repo) -and ($_.CommandLine -match 'run_live_admin\.py|local_pet\.py|main\.py\s+--mode\s+live') -or ($_.CommandLine -match 'run_live_admin\.py') } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"
ping -n 2 127.0.0.1 >nul
if not exist data mkdir data
call :find_python
if defined PY_EXE goto launch
echo [ERR] Python with vision deps missing: mss/numpy/cv2/PIL/rapidocr
call :alert "No Python with vision deps found. Set GAME_COACH_PYTHON to a working python.exe."
exit /b 1
:launch
echo [INFO] Using Python: %PY_EXE%
"%PY_EXE%" -u run_live_admin.py
exit /b 0

:find_python
set "PY_EXE="
set "WB_VER="
set "WB_HOME="
if defined GAME_COACH_PYTHON call :probe "%GAME_COACH_PYTHON%"
if defined USERPROFILE set "WB_HOME=%USERPROFILE%\.workbuddy\binaries\python"
if defined WB_HOME if exist "%WB_HOME%\versions\current" set /p WB_VER=<"%WB_HOME%\versions\current"
if defined WB_VER call :probe "%WB_HOME%\versions\%WB_VER%\python.exe"
if not defined PY_EXE call :probe "%WB_HOME%\versions\3.13.12\python.exe"
if not defined PY_EXE call :probe_py 3.13
if not defined PY_EXE call :probe_py 3.12
if not defined PY_EXE for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY_EXE call :probe "%%~P"
rem Nothing satisfied the probe: fall back to any interpreter so the log records what is missing.
if not defined PY_EXE if defined GAME_COACH_PYTHON set "PY_EXE=%GAME_COACH_PYTHON%"
if not defined PY_EXE for /f "delims=" %%P in ('where python 2^>nul') do if not defined PY_EXE set "PY_EXE=%%P"
exit /b 0

:probe
if "%~1"=="" exit /b 1
if not exist "%~1" exit /b 1
"%~1" -c "import mss,numpy,cv2,PIL,rapidocr" >nul 2>&1
if not errorlevel 1 (
  set "PY_EXE=%~1"
  exit /b 0
)
"%~1" -c "import mss,numpy,cv2,PIL,rapidocr_onnxruntime" >nul 2>&1
if not errorlevel 1 (
  set "PY_EXE=%~1"
  exit /b 0
)
exit /b 1

:probe_py
where py >nul 2>&1
if errorlevel 1 exit /b 1
for /f "delims=" %%P in ('py -%1 -c "import sys;print(sys.executable)" 2^>nul') do call :probe "%%~P"
exit /b 0

:alert
powershell -NoProfile -Command "Add-Type -AssemblyName PresentationFramework; [System.Windows.MessageBox]::Show('%~1','Game Coach')" >nul 2>&1
exit /b 0
