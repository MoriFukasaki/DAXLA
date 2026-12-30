@echo off
setlocal
set "runner=python"
if exist "%~dp0.venv\Scripts\python.exe" set "runner=%~dp0.venv\Scripts\python.exe"
if "%~1"=="" (
  "%runner%" "%~dp0minimap.py" edit --config "%~dp0outputs\parking\site-b.json"
) else (
  "%runner%" "%~dp0minimap.py" %*
)
exit /b %errorlevel%
