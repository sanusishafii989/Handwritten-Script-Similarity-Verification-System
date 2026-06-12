@echo off
REM Quick batch file to run the handwritten verification project on Windows
REM Usage: run_all.bat

cd /d "%~dp0"
python project\run_all.py
pause
