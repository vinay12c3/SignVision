@echo off
rem Finds conda wherever it is installed (double-click, cmd, or a PowerShell where conda works).
rem Sets CONDA_RUN (the conda command to call), CONDA_ROOT, and CONDA_BAT=1 when "conda activate" works.
rem Leaves CONDA_RUN empty if conda can't be found.
rem Windows's own tools (where, findstr, fc, timeout) live in System32; some PATHs lose it.
if not defined SystemRoot set "SystemRoot=C:\Windows"
set "PATH=%SystemRoot%\System32;%SystemRoot%;%SystemRoot%\System32\Wbem;%PATH%"
set "CONDA_RUN="
set "CONDA_BAT="
set "CONDA_ROOT="
where conda.bat >nul 2>nul
if not errorlevel 1 (
  set "CONDA_RUN=conda"
  set "CONDA_BAT=1"
  goto :eof
)
rem A conda-enabled PowerShell or Anaconda Prompt leaves these behind (sometimes with / slashes).
if defined CONDA_EXE call :fromfile "%CONDA_EXE:/=\%" ..
if defined CONDA_RUN goto :eof
if defined CONDA_PYTHON_EXE call :fromfile "%CONDA_PYTHON_EXE:/=\%" .
if defined CONDA_RUN goto :eof
if defined CONDA_PREFIX call :try "%CONDA_PREFIX:/=\%\..\.."
if defined CONDA_RUN goto :eof
if defined CONDA_PREFIX call :try "%CONDA_PREFIX:/=\%"
if defined CONDA_RUN goto :eof
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniconda3" "%ProgramData%\anaconda3" "%ProgramData%\miniforge3" "C:\miniconda3" "C:\anaconda3" "C:\miniforge3") do (
  if not defined CONDA_RUN call :try "%%~D"
)
goto :eof

:fromfile
rem %1 = a file inside the conda folder, %2 = how far up the conda folder is from that file's folder.
call :try "%~dp1%~2"
goto :eof

:try
if not exist "%~1\condabin\conda.bat" goto :tryexe
for %%R in ("%~1") do set "CONDA_ROOT=%%~fR"
set "PATH=%CONDA_ROOT%\condabin;%PATH%"
set "CONDA_RUN=conda"
set "CONDA_BAT=1"
goto :eof
:tryexe
if not exist "%~1\Scripts\conda.exe" goto :eof
for %%R in ("%~1") do set "CONDA_ROOT=%%~fR"
set "CONDA_RUN="%CONDA_ROOT%\Scripts\conda.exe""
goto :eof
