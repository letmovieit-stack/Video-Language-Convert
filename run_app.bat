@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ====== CONFIG ======
set "ENV_NAME=video_dub"
set "PROJECT_DIR=E:\video-lang-convert"
set "PORT=7860"
set "CONDA_ACTIVATE=C:\Users\zyong\miniconda3\Scripts\activate.bat"
REM ====================

echo.
echo [1/4] Go to project dir...
cd /d "%PROJECT_DIR%" || (echo ERROR: Cannot cd to %PROJECT_DIR% & pause & exit /b 1)

echo.
echo [2/4] Check conda activate script...
if not exist "%CONDA_ACTIVATE%" (
  echo ERROR: Cannot find conda activate.bat at:
  echo %CONDA_ACTIVATE%
  echo.
  echo Fix: edit CONDA_ACTIVATE path in run_app.bat
  pause
  exit /b 1
)

echo.
echo [3/4] Start app in a new window (with env activated)...
start "VideoDubApp" cmd /k ^
  "chcp 65001 && "%CONDA_ACTIVATE%" "%ENV_NAME%" && cd /d "%PROJECT_DIR%" && python app.py"


echo.
echo [4/4] Waiting for server 127.0.0.1:%PORT% ...
set /a COUNT=0
:WAIT_LOOP
powershell -NoProfile -Command ^
  "try { $c = New-Object Net.Sockets.TcpClient('127.0.0.1', %PORT%); $c.Close(); exit 0 } catch { exit 1 }"
if %errorlevel%==0 goto OPEN_BROWSER

set /a COUNT+=1
if %COUNT% GEQ 60 goto TIMEOUT
timeout /t 1 >nul
goto WAIT_LOOP

:OPEN_BROWSER
echo Server is up. Opening browser...
start "" "http://127.0.0.1:%PORT%"
echo Done.
exit /b 0

:TIMEOUT
echo WARNING: Server did not become ready in time.
echo Please check the "VideoDubApp" window for errors.
pause
exit /b 1
