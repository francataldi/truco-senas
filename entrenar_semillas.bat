@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
if not exist runs mkdir runs
set DESPIERTA=1
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta runs\semillas\listo.txt --horas 6
title 1/3 Entrenando 5 parejas con semillas distintas
if not exist runs\semillas\seed_4\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 3 4 || (pause & exit /b 1)
title 2/3 Juntando companeros de parejas distintas
if not exist runs\crossplay\crossplay.json "%PY%" scripts\crossplay.py --runs runs\semillas\seed_0 runs\semillas\seed_1 runs\semillas\seed_2 runs\semillas\seed_3 runs\semillas\seed_4 --short-names --matches 400 --out runs\crossplay || (pause & exit /b 1)
title 3/3 Reporte con la figura del cross-play
if not exist runs\reporte\crossplay_crossplay.png "%PY%" scripts\report.py --runs runs --out runs\reporte || (pause & exit /b 1)
echo listo> runs\semillas\listo.txt
title Semillas y cross-play terminados
pause
