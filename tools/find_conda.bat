@echo off
rem Makes "conda" available to the .bat scripts, wherever Miniconda/Anaconda is installed:
rem from Explorer, cmd, or a PowerShell window where conda already works.
where conda >nul 2>nul
if not errorlevel 1 goto :eof
rem A conda-enabled PowerShell or Anaconda Prompt sets CONDA_EXE (...\Scripts\conda.exe).
if defined CONDA_EXE for %%E in ("%CONDA_EXE%") do (
  if exist "%%~dpE..\condabin\conda.bat" set "PATH=%%~dpE..\condabin;%PATH%"
)
where conda >nul 2>nul
if not errorlevel 1 goto :eof
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniforge3" "C:\miniconda3" "C:\anaconda3" "C:\miniforge3") do (
  if exist "%%~D\condabin\conda.bat" set "PATH=%%~D\condabin;%PATH%"
)
