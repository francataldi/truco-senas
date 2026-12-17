@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
if not exist runs mkdir runs
set DESPIERTA=1
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta runs\listo_principales.txt --horas 12
title 1/6 Entrenando la IA con senas
if not exist runs\parejas_senas\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_principal.yaml || (pause & exit /b 1)
title 2/6 Entrenando la IA sin senas
if not exist runs\parejas_sin_senas\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_sin_senas.yaml || (pause & exit /b 1)
title 3/6 Entrenando la IA con espias
if not exist runs\parejas_espias\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_espias.yaml || (pause & exit /b 1)
title 4/6 Entrenando la IA de mano a mano corta
if not exist runs\duelo\iter_001500.pt "%PY%" scripts\train_ppo.py --config configs\ppo_duelo_corto.yaml || (pause & exit /b 1)
title 5/6 Entrenando el bot de teoria de juegos
if not exist runs\cfr\heads_up.npz "%PY%" scripts\train_cfr.py --iterations 1000000 --workers 5 --out runs\cfr\heads_up.npz || (pause & exit /b 1)
title 6/6 Analizando los idiomas de senas
if not exist runs\parejas_senas\senas\diccionario.json "%PY%" scripts\analyze_signals.py --checkpoint runs\parejas_senas\last.pt || (pause & exit /b 1)
if not exist runs\parejas_espias\senas\diccionario.json "%PY%" scripts\analyze_signals.py --checkpoint runs\parejas_espias\last.pt || (pause & exit /b 1)
echo listo> runs\listo_principales.txt
title Corridas cortas terminadas
pause
