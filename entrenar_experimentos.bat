@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
call scripts\buscar_python.bat
if not defined PY (pause & exit /b 1)
"%PY%" -m pytest -q || (pause & exit /b 1)
set X=runs_experimentos
set E=%X%\partido
set B=%X%\barrido_espias
set L=runs_largo
if not exist %X% mkdir %X%
set DESPIERTA=1
start "Manteniendo la PC despierta" /min cmd /c mantener_despierta.bat --hasta %X%\experimentos_listo.txt --horas 20

title 1/21 Recompensa por partido: entrenando la IA con senas
if not exist %E%\parejas_partido\iter_002000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_principal_partido.yaml || (pause & exit /b 1)
title 2/21 Recompensa por partido: control por puntos de la IA con senas
if not exist %E%\parejas_puntos\iter_002000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_principal_puntos_control.yaml || (pause & exit /b 1)
title 3/21 Recompensa por partido: entrenando la IA de mano a mano
if not exist %E%\duelo_partido\iter_002000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_duelo_partido.yaml || (pause & exit /b 1)
title 4/21 Recompensa por partido: control por puntos de la IA de mano a mano
if not exist %E%\duelo_puntos\iter_002000.pt "%PY%" scripts\train_ppo.py --config configs\ppo_duelo_puntos_control.yaml || (pause & exit /b 1)
title 5/21 Midiendo la recompensa por partido
if not exist %E%\parejas_partido_vs_control.json "%PY%" scripts\comparar.py --a ppo:%E%\parejas_partido\last.pt --b ppo:%E%\parejas_puntos\last.pt --matches 2000 --workers 5 --json %E%\parejas_partido_vs_control.json || (pause & exit /b 1)
if not exist %E%\duelo_partido_vs_control.json "%PY%" scripts\comparar.py --a ppo:%E%\duelo_partido\last.pt --b ppo:%E%\duelo_puntos\last.pt --players 2 --matches 2000 --workers 5 --json %E%\duelo_partido_vs_control.json || (pause & exit /b 1)
if not exist %E%\parejas_partido\vs_clasico.json "%PY%" scripts\comparar.py --a ppo:%E%\parejas_partido\last.pt --matches 2000 --workers 5 --json %E%\parejas_partido\vs_clasico.json || (pause & exit /b 1)
if not exist %E%\parejas_puntos\vs_clasico.json "%PY%" scripts\comparar.py --a ppo:%E%\parejas_puntos\last.pt --matches 2000 --workers 5 --json %E%\parejas_puntos\vs_clasico.json || (pause & exit /b 1)
if not exist %E%\duelo_partido\vs_clasico.json "%PY%" scripts\comparar.py --a ppo:%E%\duelo_partido\last.pt --players 2 --matches 2000 --workers 5 --json %E%\duelo_partido\vs_clasico.json || (pause & exit /b 1)
if not exist %E%\duelo_puntos\vs_clasico.json "%PY%" scripts\comparar.py --a ppo:%E%\duelo_puntos\last.pt --players 2 --matches 2000 --workers 5 --json %E%\duelo_puntos\vs_clasico.json || (pause & exit /b 1)
if not exist %E%\parejas_partido\finales_vs_original.json "%PY%" scripts\medir_finales.py --agente ppo:%E%\parejas_partido\last.pt --rival ppo:%L%\parejas_senas\last.pt --tabla configs\probabilidad_ganar_parejas.json --manos 20000 --partidos 5000 --workers 5 --json %E%\parejas_partido\finales_vs_original.json || (pause & exit /b 1)
if not exist %E%\parejas_puntos\finales_vs_original.json "%PY%" scripts\medir_finales.py --agente ppo:%E%\parejas_puntos\last.pt --rival ppo:%L%\parejas_senas\last.pt --tabla configs\probabilidad_ganar_parejas.json --manos 20000 --partidos 5000 --workers 5 --json %E%\parejas_puntos\finales_vs_original.json || (pause & exit /b 1)
if not exist %E%\duelo_partido\finales_vs_original.json "%PY%" scripts\medir_finales.py --agente ppo:%E%\duelo_partido\last.pt --rival ppo:%L%\duelo\last.pt --tabla configs\probabilidad_ganar_mano_a_mano.json --manos 20000 --partidos 5000 --workers 5 --json %E%\duelo_partido\finales_vs_original.json || (pause & exit /b 1)
if not exist %E%\duelo_puntos\finales_vs_original.json "%PY%" scripts\medir_finales.py --agente ppo:%E%\duelo_puntos\last.pt --rival ppo:%L%\duelo\last.pt --tabla configs\probabilidad_ganar_mano_a_mano.json --manos 20000 --partidos 5000 --workers 5 --json %E%\duelo_puntos\finales_vs_original.json || (pause & exit /b 1)
if not exist %E%\resumen.md "%PY%" scripts\resumen_partido.py --base %E% || (pause & exit /b 1)

title 6/21 Explotador de la IA de mano a mano
if not exist %X%\explotador_duelo\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\explotador_duelo.yaml || (pause & exit /b 1)
title 7/21 Explotador del bot de teoria de juegos
if not exist %X%\explotador_teoria_de_juegos\iter_003000.pt "%PY%" scripts\train_ppo.py --config configs\explotador_teoria_de_juegos.yaml || (pause & exit /b 1)
title 8/21 Explotador de la IA con senas
if not exist %X%\explotador_senas\iter_001800.pt "%PY%" scripts\train_ppo.py --config configs\explotador_senas.yaml || (pause & exit /b 1)
title 9/21 Explotador de la IA sin senas
if not exist %X%\explotador_sin_senas\iter_001800.pt "%PY%" scripts\train_ppo.py --config configs\explotador_sin_senas.yaml || (pause & exit /b 1)
title 10/21 Explotador de la IA con espias
if not exist %X%\explotador_espias\iter_001800.pt "%PY%" scripts\train_ppo.py --config configs\explotador_espias.yaml || (pause & exit /b 1)
title 11/21 Explotador del jugador clasico
if not exist %X%\explotador_clasico\iter_001800.pt "%PY%" scripts\train_ppo.py --config configs\explotador_clasico.yaml || (pause & exit /b 1)
title 12/21 Midiendo cada explotador contra su rival y desde donde arranco
if not exist %X%\explotador_duelo\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_duelo\last.pt --b ppo:%L%\duelo\last.pt --players 2 --matches 2000 --workers 5 --json %X%\explotador_duelo\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_teoria_de_juegos\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_teoria_de_juegos\last.pt --b cfr:%L%\cfr\heads_up.npz --players 2 --matches 2000 --workers 5 --json %X%\explotador_teoria_de_juegos\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_senas\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_senas\last.pt --b ppo:%L%\parejas_senas\last.pt --matches 2000 --workers 5 --json %X%\explotador_senas\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_sin_senas\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_sin_senas\last.pt --b ppo:%L%\parejas_sin_senas\last.pt --no-signals --matches 2000 --workers 5 --json %X%\explotador_sin_senas\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_espias\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_espias\last.pt --b ppo:%L%\parejas_espias\last.pt --spy 0.5 --matches 2000 --workers 5 --json %X%\explotador_espias\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_clasico\vs_rival.json "%PY%" scripts\comparar.py --a ppo:%X%\explotador_clasico\last.pt --b heuristic --matches 2000 --workers 5 --json %X%\explotador_clasico\vs_rival.json || (pause & exit /b 1)
if not exist %X%\explotador_teoria_de_juegos\vs_rival_inicio.json "%PY%" scripts\comparar.py --a ppo:%L%\duelo\last.pt --b cfr:%L%\cfr\heads_up.npz --players 2 --matches 2000 --workers 5 --json %X%\explotador_teoria_de_juegos\vs_rival_inicio.json || (pause & exit /b 1)
if not exist %X%\explotador_clasico\vs_rival_inicio.json "%PY%" scripts\comparar.py --a ppo:%L%\parejas_senas\last.pt --b heuristic --matches 2000 --workers 5 --json %X%\explotador_clasico\vs_rival_inicio.json || (pause & exit /b 1)

title 13/21 Senas simultaneas, 3 semillas
if not exist %B%\simultaneas_0.2\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.2 --simultaneas --out %B%\simultaneas_0.2\seed_{seed} || (pause & exit /b 1)

title 14/21 Barrido de espias: los rivales ven el 0 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0 --out %B%\espias_0\seed_{seed} || (pause & exit /b 1)
title 15/21 Barrido de espias: los rivales ven el 10 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0.1\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.1 --out %B%\espias_0.1\seed_{seed} || (pause & exit /b 1)
title 16/21 Barrido de espias: los rivales ven el 20 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0.2\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.2 --out %B%\espias_0.2\seed_{seed} || (pause & exit /b 1)
title 17/21 Barrido de espias: los rivales ven el 35 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0.35\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.35 --out %B%\espias_0.35\seed_{seed} || (pause & exit /b 1)
title 18/21 Barrido de espias: los rivales ven el 50 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0.5\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.5 --out %B%\espias_0.5\seed_{seed} || (pause & exit /b 1)
title 19/21 Barrido de espias: los rivales ven el 75 por ciento de los gestos, 3 semillas
if not exist %B%\espias_0.75\seed_2\iter_000800.pt "%PY%" scripts\train_seeds.py --config configs\ppo_semillas.yaml --seeds 0 1 2 --spy 0.75 --out %B%\espias_0.75\seed_{seed} || (pause & exit /b 1)

title 20/21 Analizando el barrido de espias y las senas simultaneas
if not exist %B%\resultados\barrido.json "%PY%" scripts\barrido_espias.py --base %B% --out %B%\resultados --workers 5 || (pause & exit /b 1)
title 21/21 Juntando la explotabilidad
if not exist %X%\explotabilidad\explotabilidad.json "%PY%" scripts\explotabilidad.py --base %X% --out %X%\explotabilidad || (pause & exit /b 1)
echo listo> %X%\experimentos_listo.txt
title Experimentos terminados
pause
