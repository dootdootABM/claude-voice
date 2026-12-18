@echo off
rem front-stats.cmd - how quickly and cheaply the voice front end answered, per session (see sidecar\front_stats.py).
rem `front-stats --last 3` for the newest three sessions; give session folders to pick them.
setlocal
set "SIDECAR=%~dp0..\sidecar"
set "PY=python"
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
%PY% "%SIDECAR%\front_stats.py" %*
exit /b %ERRORLEVEL%
