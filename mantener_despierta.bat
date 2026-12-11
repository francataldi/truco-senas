@echo off
cd /d "%~dp0"
title Manteniendo la PC despierta
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY set PY=python
"%PY%" scripts\mantener_despierta.py %*
if not defined DESPIERTA pause
