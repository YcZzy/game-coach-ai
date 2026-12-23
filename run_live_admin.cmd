@echo off
rem Launch Game Coach live mode with administrator privileges.
rem The game (MSango.bin) runs elevated, and Windows UIPI blocks a non-elevated
rem process from reading the F8 push-to-talk key while the game is in the foreground.
rem Double-click this file (or right-click -> Run as administrator); log goes to data\live_run.log.
rem NOTE: an elevated shell rebuilds PATH from the registry, where the system
rem Python may lack the vision deps. Probe candidates and pick one that imports them.
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -NoProfile -Command "Start-Process -FilePath '%~f0' -Verb RunAs -WindowStyle Hidden"
  exit /b
)
cd /d "%~dp0"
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
