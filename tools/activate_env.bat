@echo off
rem Puts the "signvision" environment on PATH. Call tools\find_conda.bat first.
rem Errorlevel 1 if the environment can't be found.
if /i "%CONDA_DEFAULT_ENV%"=="signvision" exit /b 0
if defined SV_CONDA_ACTIVATE goto :activate
rem Only conda.exe was found: put the environment on PATH the way "conda activate" does.
set "_ENV="
if defined SV_CONDA_ROOT if exist "%SV_CONDA_ROOT%\envs\signvision\python.exe" set "_ENV=%SV_CONDA_ROOT%\envs\signvision"
if not defined _ENV if exist "%USERPROFILE%\.conda\envs\signvision\python.exe" set "_ENV=%USERPROFILE%\.conda\envs\signvision"
if not defined _ENV exit /b 1
set "PATH=%_ENV%;%_ENV%\Library\mingw-w64\bin;%_ENV%\Library\usr\bin;%_ENV%\Library\bin;%_ENV%\Scripts;%_ENV%\bin;%PATH%"
set "CONDA_PREFIX=%_ENV%"
set "CONDA_DEFAULT_ENV=signvision"
exit /b 0

:activate
call conda activate signvision
