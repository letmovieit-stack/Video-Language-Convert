@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM =========================
REM  One-click installer (Windows)
REM  Run in Anaconda Prompt
REM =========================

set "ENV_NAME=video_dub"
set "PY_VER=3.10"

echo.
echo [1/7] Checking conda ...

REM Use "conda --version" to verify, avoid fragile redirections
conda --version
if errorlevel 1 (
  echo ERROR: conda not found.
  echo Please run this script in "Anaconda Prompt" (Miniconda/Anaconda).
  pause
  exit /b 1
)

echo.
echo [2/7] Creating conda environment "%ENV_NAME%" (Python %PY_VER%) if not exists ...

REM Check env existence using conda itself
for /f "tokens=1" %%E in ('conda env list') do (
  if /i "%%E"=="%ENV_NAME%" set "ENV_EXISTS=1"
)

if not defined ENV_EXISTS (
  echo Creating environment...
  conda create -n %ENV_NAME% python=%PY_VER% -y
  if errorlevel 1 (
    echo ERROR: conda create failed.
    pause
    exit /b 1
  )
) else (
  echo Environment already exists: %ENV_NAME%
)

echo.
echo [3/7] Activating environment ...
call conda activate %ENV_NAME%
if errorlevel 1 (
  echo ERROR: conda activate failed.
  pause
  exit /b 1
)

echo.
echo [4/7] Installing ffmpeg via conda-forge ...
conda install -c conda-forge ffmpeg -y
if errorlevel 1 (
  echo ERROR: ffmpeg install failed.
  pause
  exit /b 1
)

echo.
echo [5/7] Installing CPU PyTorch ...
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo ERROR: PyTorch install failed.
  pause
  exit /b 1
)

echo.
echo [6/7] Installing Python requirements ...
if not exist requirements.txt (
  echo ERROR: requirements.txt not found in current folder.
  echo Please put install_windows.bat in the project root.
  pause
  exit /b 1
)

python -m pip install -r requirements.txt
if errorlevel 1 (
  echo ERROR: pip install -r requirements.txt failed.
  pause
  exit /b 1
)

echo.
echo [7/7] Creating folders (outputs/temp/piper/voices) ...
if not exist outputs mkdir outputs
if not exist temp mkdir temp
if not exist piper mkdir piper
if not exist voices mkdir voices

echo.
echo Verifying ffmpeg ...
ffmpeg -version
if errorlevel 1 (
  echo WARNING: ffmpeg not working. Try reopening Anaconda Prompt and run: ffmpeg -version
) else (
  echo OK: ffmpeg works.
)

echo.
choice /M "Optional: Download piper.exe (TTS engine) now"
if errorlevel 2 goto SKIP_PIPER

echo Downloading Piper for Windows (amd64) into .\piper\ ...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$url='https://sourceforge.net/projects/piper-tts.mirror/files/2023.11.14-2/piper_windows_amd64.zip/download';" ^
  "$zip='piper_windows_amd64.zip';" ^
  "Invoke-WebRequest -Uri $url -OutFile $zip; " ^
  "Expand-Archive -Path $zip -DestinationPath 'piper_tmp' -Force; " ^
  "$exe = Get-ChildItem -Recurse 'piper_tmp' | Where-Object { $_.Name -ieq 'piper.exe' } | Select-Object -First 1; " ^
  "if ($exe -eq $null) { throw 'piper.exe not found in zip'; } " ^
  "Copy-Item $exe.FullName 'piper\piper.exe' -Force; " ^
  "Remove-Item $zip -Force; Remove-Item 'piper_tmp' -Recurse -Force; " ^
  "Write-Host 'Done: piper\piper.exe'"

:SKIP_PIPER
echo.
echo =========================
echo DONE ✅ Environment ready.
echo Next steps:
echo 1) Put Piper voice models (*.onnx and *.onnx.json) into .\voices\
echo 2) Run:  conda activate %ENV_NAME%
echo 3) Run:  python app.py
echo =========================
echo.
pause
endlocal
