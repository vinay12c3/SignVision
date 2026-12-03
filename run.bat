@echo off
rem SignVision: the one command. Installs whatever is missing, then starts the app at http://localhost:8000.
rem The first run takes 5-15 minutes (about 1.5 GB). Later runs start in seconds. Close this window to stop.
setlocal
cd /d "%~dp0"
call tools\find_conda.bat
where conda >nul 2>nul
if errorlevel 1 (
  echo.
  echo [X] Conda was not found. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html
  echo     then open "Anaconda Prompt" from the Start menu and run run.bat again.
  pause
  exit /b 1
)

rem 1. Python environment: (re)install only when environment.yml changed since the last install.
fc /b environment.yml .installed-environment.yml >nul 2>nul
if errorlevel 1 (
  echo.
  echo === Installing Python libraries. The first time takes 5-15 minutes ===
  call conda env list | findstr /b /c:"signvision " >nul
  if errorlevel 1 (
    call conda env create -f environment.yml
  ) else (
    call conda env update -n signvision -f environment.yml --prune
  )
  if errorlevel 1 goto :fail
  copy /y environment.yml .installed-environment.yml >nul
)
call conda activate signvision
if errorlevel 1 goto :fail
where npm >nul 2>nul
if errorlevel 1 (
  call conda install -y -n signvision -c conda-forge nodejs=20
  if errorlevel 1 goto :fail
)

rem 2. Web app: install packages when package-lock.json changed, then build.
pushd frontend
fc /b package-lock.json node_modules\.installed-lock.json >nul 2>nul
if errorlevel 1 (
  echo.
  echo === Installing web app packages ===
  call npm install --no-audit --no-fund
  if errorlevel 1 (popd & goto :fail)
  copy /y package-lock.json node_modules\.installed-lock.json >nul
)
echo.
echo === Building the web app ===
call npm run build
if errorlevel 1 (popd & goto :fail)
popd

rem 3. Speech model for Conversation (one time, about 145 MB). The app still works without it.
pushd backend
if not exist assets\whisper-base.en\model.bin (
  echo.
  echo === Downloading the speech model, about 145 MB ===
  python -m scripts.download_speech_model
  if errorlevel 1 echo [!] Could not download it now; run.bat tries again next time.
)

echo.
echo  SignVision is starting. Your browser will open http://localhost:8000
echo  Keep this window open while you use the app. Close it to stop.
echo.
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8000"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
popd
pause
exit /b 0

:fail
echo.
echo [X] Stopped because of the error above. Check your internet connection and run run.bat again.
pause
exit /b 1
