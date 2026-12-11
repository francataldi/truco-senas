@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
set E=runs_experimentos
if not exist %E% mkdir %E%
set DESPIERTA=1
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta %E%\listo.txt --horas 12
title 1/6 Entrenando el control sin bonus ni cabeza auxiliar
if not exist %E%\parejas_sin_sesgos\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_sin_sesgos.yaml || (pause & exit /b 1)
title 2/6 Entrenando el control sin bonus de informacion
if not exist %E%\parejas_sin_bonus\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_sin_bonus.yaml || (pause & exit /b 1)
title 3/6 Entrenando el control sin cabeza auxiliar
if not exist %E%\parejas_sin_aux\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_sin_aux.yaml || (pause & exit /b 1)
title 4/6 Analizando los idiomas de los controles
if not exist %E%\parejas_sin_sesgos\senas\diccionario.json "%PY%" scripts\analyze_signals.py --checkpoint %E%\parejas_sin_sesgos\last.pt || (pause & exit /b 1)
if not exist %E%\parejas_sin_bonus\senas\diccionario.json "%PY%" scripts\analyze_signals.py --checkpoint %E%\parejas_sin_bonus\last.pt || (pause & exit /b 1)
if not exist %E%\parejas_sin_aux\senas\diccionario.json "%PY%" scripts\analyze_signals.py --checkpoint %E%\parejas_sin_aux\last.pt || (pause & exit /b 1)
title 5/6 Ablaciones con partidos duplicados
if not exist %E%\ablaciones_duplicado\parejas_senas\ablaciones.json "%PY%" scripts\ablations.py --checkpoint runs\parejas_senas\last.pt --matches 1000 --duplicado --out %E%\ablaciones_duplicado\parejas_senas || (pause & exit /b 1)
if not exist %E%\ablaciones_duplicado\parejas_sin_sesgos\ablaciones.json "%PY%" scripts\ablations.py --checkpoint %E%\parejas_sin_sesgos\last.pt --matches 1000 --duplicado --out %E%\ablaciones_duplicado\parejas_sin_sesgos || (pause & exit /b 1)
if not exist %E%\ablaciones_duplicado\parejas_sin_bonus\ablaciones.json "%PY%" scripts\ablations.py --checkpoint %E%\parejas_sin_bonus\last.pt --matches 1000 --duplicado --out %E%\ablaciones_duplicado\parejas_sin_bonus || (pause & exit /b 1)
if not exist %E%\ablaciones_duplicado\parejas_sin_aux\ablaciones.json "%PY%" scripts\ablations.py --checkpoint %E%\parejas_sin_aux\last.pt --matches 1000 --duplicado --out %E%\ablaciones_duplicado\parejas_sin_aux || (pause & exit /b 1)
title 6/6 Reporte de los controles
if not exist %E%\reporte\resumen.json "%PY%" scripts\report.py --runs %E% --out %E%\reporte || (pause & exit /b 1)
echo listo> %E%\listo.txt
title Controles terminados
pause
