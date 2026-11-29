@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY set PY=python
set RUNS=runs
if exist runs_largo set RUNS=runs_largo
"%PY%" scripts\serve.py --open --runs %RUNS% %* || pause
