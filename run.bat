@echo off
rem SignVision: the one command. Installs whatever is missing, then starts the app at http://localhost:8000.
rem The first run takes 5-15 minutes (about 1.5 GB). Later runs start in seconds. Close this window to stop.
setlocal
cd /d "%~dp0"
call tools\find_conda.bat
if not defined CONDA_RUN if /i not "%CONDA_DEFAULT_ENV%"=="signvision" goto :noconda

rem 1. Python environment: install or update only when environment.yml changed since the last install.
fc /b environment.yml .installed-environment.yml >nul 2>nul
if not errorlevel 1 goto :env_ready
if not defined CONDA_RUN (
  echo [!] Could not find the conda program to update the Python libraries.
  echo     Using the active "signvision" environment as it is.
  goto :env_ready
)
echo.
echo === Installing Python libraries. The first time takes 5-15 minutes ===
if /i "%CONDA_DEFAULT_ENV%"=="signvision" goto :env_update
call %CONDA_RUN% env list | findstr /b /c:"signvision " >nul
if not errorlevel 1 goto :env_update
call %CONDA_RUN% env create -f environment.yml
if errorlevel 1 goto :fail
goto :env_installed
:env_update
call %CONDA_RUN% env update -n signvision -f environment.yml --prune
if errorlevel 1 goto :fail
:env_installed
copy /y environment.yml .installed-environment.yml >nul
:env_ready
call tools\activate_env.bat
if errorlevel 1 goto :noenv

where npm >nul 2>nul
if not errorlevel 1 goto :node_ready
if not defined CONDA_RUN goto :nonode
call %CONDA_RUN% install -y -n signvision -c conda-forge nodejs=20
if errorlevel 1 goto :fail
call tools\activate_env.bat
:node_ready

rem 2. Web app: install packages when package-lock.json changed, then build.
pushd frontend
fc /b package-lock.json node_modules\.installed-lock.json >nul 2>nul
if not errorlevel 1 goto :packages_ready
echo.
echo === Installing web app packages ===
call npm install --no-audit --no-fund
if errorlevel 1 (popd & goto :fail)
copy /y package-lock.json node_modules\.installed-lock.json >nul
:packages_ready
echo.
echo === Building the web app ===
call npm run build
if errorlevel 1 (popd & goto :fail)
popd

rem 3. Speech model for Conversation (one time, about 145 MB). The app still works without it.
pushd backend
if exist assets\whisper-base.en\model.bin goto :speech_ready
echo.
echo === Downloading the speech model, about 145 MB ===
python -m scripts.download_speech_model
if errorlevel 1 echo [!] Could not download it now; run.bat tries again next time.
:speech_ready

echo.
echo  SignVision is starting. Your browser will open http://localhost:8000
echo  Keep this window open while you use the app. Close it to stop.
echo.
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8000"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
popd
pause
exit /b 0

:noconda
echo.
echo [X] Conda was not found. Install Miniconda from https://docs.conda.io/en/latest/miniconda.html
echo     then open "Anaconda Prompt" from the Start menu and run run.bat again.
echo     Or, in a window where conda works: conda activate signvision, then run.bat
pause
exit /b 1

:noenv
echo.
echo [X] The "signvision" Python environment was not found. Run: conda activate signvision
echo     and then run.bat again, from the same window.
pause
exit /b 1

:nonode
echo.
echo [X] Node.js was not found. Run: conda install -n signvision -c conda-forge nodejs=20
pause
exit /b 1

:fail
echo.
echo [X] Stopped because of the error above. Check your internet connection and run run.bat again.
pause
exit /b 1
