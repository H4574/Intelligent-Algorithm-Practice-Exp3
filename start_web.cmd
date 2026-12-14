@echo off
setlocal
cd /d "%~dp0"
set "EXP3_OPEN=1"
".venv-all\Scripts\python.exe" -s -u -m web_lab.deploy
pause
