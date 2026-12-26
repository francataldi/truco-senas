# truco-senas · detalles técnicos

Aprendizaje por refuerzo multiagente con PPO y parámetros compartidos, comunicación emergente, un baseline de teoría de juegos con MCCFR y una demo que corre entera en el navegador con Pyodide. La explicación para no especialistas está en el [README](README.md).

## Cómo funciona

```mermaid
flowchart LR
    M["motor de truco<br/>reglas, envido, truco, señas"] --> E["codificación<br/>mano → vector de 699"]
    E --> N["red compartida 3×512<br/>política · valor · cartas del compañero"]
    N -- "acción con máscara de legales" --> M
    N --> P["PPO con self-play<br/>GAE · pool de rivales congelados"]
    P --> N
    N --> A["análisis<br/>diccionario · ablaciones · cross-play · liga · fuentes de puntos"]
    N -- "exportada a numpy" --> W["demo en el navegador<br/>Pyodide"]
```

- **Self-play con parámetros compartidos.** Los 4 asientos usan la misma red, un MLP de 3 capas de 512 (Linear, LayerNorm, GELU) con 901.148 parámetros y tres cabezas: política, valor y auxiliar. La observación es relativa al que mira. En el 20% de las manos una pareja juega contra una foto congelada de una versión anterior, sacada de un pool de 20.
- **Episodio = una mano**, que arranca con un marcador sorteado (30% de las veces 0 a 0), así aprende los finales de partido y la falta envido. La recompensa es la diferencia de puntos de la mano dividida por 4, con γ = 1 y λ = 0,95.
- **La fase de señas es parte del juego.** Antes de la mano cada jugador elige uno de 8 gestos (acciones 11 a 18). El compañero siempre lo ve y cada rival lo ve con probabilidad `spy_prob`. Las acciones ilegales reciben un logit de −10⁹.
- **Cabeza auxiliar** (`aux_coef: 0.1`): predice 8 rasgos de la mano del compañero, como "tiene el ancho de espada" o "tiene 30 de envido". Es un sesgo del que escucha: el gradiente no pasa por el gesto elegido. Es lo que la demo muestra en "Qué puede tener tu compañero".
- **Bonus de información** (`signal_coef: 0.05`): premia que la seña dependa del estado del jugador, sin decir de qué. Es un sesgo de señalización positiva como el de [Eccles et al., 2019](https://arxiv.org/abs/1912.05676):

$$
\mathcal{B} = \mathcal{H}\big(\bar\pi_{\text{seña}}\big) - \frac{1}{N}\sum_{i=1}^{N} \mathcal{H}\big(\pi_{\text{seña}}(\cdot \mid s_i)\big)
$$

- **PPO** con ventajas GAE, recorte, bonus de entropía y learning rate con decaimiento coseno:

$$
L(\theta) = -\,\mathbb{E}_t\Big[\min\big(\rho_t \hat A_t,\ \operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\,\hat A_t\big)\Big] + c_v\,\mathbb{E}_t\big[(V_\theta(s_t) - \hat R_t)^2\big] - c_e\,\mathbb{E}_t\big[\mathcal{H}(\pi_\theta(\cdot \mid s_t))\big]
$$

- **Información mutua** entre la seña S y un rasgo H de la mano, con un intervalo bootstrap y una nula por permutación:

$$
I(S;H) = \sum_{s,h} p(s,h)\,\log_2 \frac{p(s,h)}{p(s)\,p(h)}
$$

- **Acierto**, la medida que usa el README: la probabilidad de adivinar la categoría de la mejor carta con la mejor regla posible, sin la seña y con ella:

$$
\text{acierto}_{\text{sin}} = \max_h p(h) \qquad \text{acierto}_{\text{con}} = \sum_s p(s)\,\max_h p(h \mid s)
$$

- **MCCFR** para el mano a mano: muestreo externo, CFR lineal y abstracción de cartas por fuerza, envido en 5 tramos, marcador en 2 y apuestas compactas. Las claves se hashean a int64 y los regrets van en float32, en una tabla de memoria compartida entre procesos (unos 56 bytes por infoset). Cinco millones de iteraciones (un millón en cada uno de 5 procesos) usaron unos 307 MB de memoria por proceso, con 662.390 infosets en la tabla; la política exportada tiene 627.588 infosets y pesa 5,3 MB (`runs_largo/cfr/heads_up.json`).
- **Rendimiento:** en cada iteración 5 procesos generan 1.024 manos cada uno, 128 a la vez, y después se hacen 4 épocas de PPO con minibatch de 8.192 en bf16. La corrida larga de la IA con señas son 12.000 iteraciones, 61,4 millones de manos, con unas 4,9 horas de rollouts y actualizaciones (`metrics.csv`).
- **Reglamento simplificado:** solo responde el rival que sigue al que canta; irse al mazo en la primera baza da 1 punto aunque no se haya cantado envido; en pareja, irse al mazo termina la mano para los dos (`TrucoHand.step` con `MAZO` llama a `_finish` a favor del equipo rival), cuando en el truco real el compañero puede seguir jugando; la falta envido vale lo que le falta para ganar al que va adelante; sin flor.
- **En el navegador:** las redes se exportan a numpy y se reimplementan sin torch, con GELU vía `erf` aproximada: en float32 coinciden con PyTorch hasta 3·10⁻⁶. La demo usa pesos float16 (las probabilidades cambian menos de 0,01). Todo `demo/service.py` corre dentro de Pyodide 0.27.8; `truco/web/js/api.js` le habla a Pyodide cuando la página tiene `data-backend="local"`.

## Las mediciones, con su nombre técnico

Todo sale de las corridas largas (`runs_largo/`, generadas por `entrenar_todo.bat` salvo donde se indica un comando aparte). Las filas marcadas *corta* vienen de las corridas cortas (`runs/`, `runs_experimentos/`) porque no tienen equivalente largo.

| Medición | Resultado | De dónde sale |
|---|---|---|
| Entrenamiento de la IA con señas | 12.000 iteraciones, 61.440.000 manos; 4,9 h sumando `rollout_s` y `update_s` (sin evaluaciones ni guardado) | `runs_largo/parejas_senas/config.json` y `metrics.csv` |
| Entrenamiento de la IA de mano a mano | 6.000 iteraciones, 30.720.000 manos (la corta, `ppo_duelo_corto.yaml`: 1.500 iteraciones, 3,1 M) | `runs_largo/duelo/metrics.csv` |
| IA con señas contra el heurístico, 2.000 duplicados | 76,9% (75,0 a 78,7), +0,32 por mano (0,29 a 0,34) | `runs_largo/parejas_senas/vs_heuristico.json` |
| Lo que dice la demo contra el heurístico (`evaluate.py --duplicado`, 2.000 partidos, redondeado al entero más cercano) | con señas 76,9% (75,0 a 78,7) → 77; con espías 73,5% (71,5 a 75,3) → 73; sin señas, en una mesa sin señas (`--no-signals`) 86,7% (85,1 a 88,1) → 87; mano a mano, con el modelo entrenado por partido, 87,0% (85,5 a 88,4) → 87; teoría de juegos 76,9% (75,0 a 78,7) → 77 | `runs_largo/*/vs_heuristico.json`, `runs_experimentos/partido/duelo_partido/vs_heuristico.json` y `runs_largo/cfr/heads_up_vs_heuristico.json`, que `build_web.py` copia a la demo |
| Información de la seña sobre la mejor carta, 0 a 0, 20.000 manos | juntando posiciones 0,43 bits (bootstrap 0,427 a 0,438; nula p95 0,0005); condicionada a la posición 0,57; mano 0,42, segundo 0,47, tercero 0,66, pie 0,71 | `analyze_signals.py` (campo `por_posicion`) y `runs_largo/posiciones/parejas_senas.json` |
| Acierto sobre la mejor carta | sin seña 22,1%; con seña juntando posiciones 34,3%; por posición 35,8 · 31,4 · 42,8 · 43,0% (promedio 38,3%) | `acierto_carta` en `runs_largo/posiciones/parejas_senas.json` |
| Diccionario gesto × posición | tabla del README: para cada gesto con uso ≥ 2% en esa posición, el enunciado sobre la mano con p ≥ 0,4, lift ≥ 1,2 y máxima divergencia de Kullback-Leibler binaria contra la base; uso < 2% es "no la usa". Gesto de "nada": guiño 77% del mano, ojos cerrados 59% del segundo, boca a la derecha 48% del tercero. Bases: ancho o siete bravo 28%, tres 22%, dos o peor 50%, envido 27 o más 25% | `gestos[].significado` y `carta_base` en `runs_largo/posiciones/parejas_senas.json` |
| Diálogo: la seña depende de la del compañero | I(seña del tercero; seña del mano) 0,090 bits, pie y segundo 0,080. Tras "boca a la izquierda" del mano, el tercero hace boca a la derecha el 92% y cejas el 6% (30 o más de envido 94%); tras guiño o beso, boca a la derecha es "a lo sumo un dos" 100% y cejas "un tres" 51 y 53% | `respuesta` y `diccionario_segun_compañero` en el mismo JSON |
| Lo que entiende el compañero contra un rival | sobre la mejor carta del tercero: 0,79 bits condicionando a la seña del mano, 0,66 con la seña suelta; pie 0,77 y 0,71 | `compañero_carta` y `rival_ve_solo_esta_carta` en el mismo JSON |
| Marcador 15 a 15 | por posición 0,51 bits (juntando 0,37): mano 0,40, segundo 0,43, tercero 0,66, pie 0,54 (a 0 a 0: 0,42 · 0,47 · 0,66 · 0,71); tercero y pie con el mismo significado para cada gesto que a 0 a 0, pero el pie hace labio mordido el 54% (36% a 0 a 0), que ahí anuncia ancho o siete bravo el 42,5%; beso del mano 43% sin significado claro; el segundo hace lengua afuera el 69%. Lo que decía antes el README ("a 15 a 15, ojos cerrados pasa a anunciar envido") venía del modelo corto y no se sostiene con el largo | `figura_posiciones.py --marcador 15 15` |
| Marcador sorteado (30% de las veces 0 a 0) | juntando 0,36 bits (0,355 a 0,366), por posición 0,49 | `figura_posiciones.py --zero-score-prob 0.3` |
| Ablaciones espejo de la IA con señas, 1.000 duplicados por condición | control 50,2% (47,1 a 53,3); escuchar 17 pts (14 a 20); señalar 18 (15 a 21); todas 22 (20 a 25); espiar 4 (0 a 7; 3,5 con IC 0,4 a 6,6); rivales mezclados 6 (3 a 9). Ajustados por el control cambian menos de 0,1 pts | `runs_largo/ablaciones/parejas_senas/ablaciones.json` |
| Ablaciones espejo de la IA con espías (`spy_prob: 0.5`) | control 50,3% (47,2 a 53,4); escuchar 10 (7 a 13); señalar −3 (−6 a 0; ajustado −2,8, IC −5,4 a −0,1); todas 11 (8 a 14); espiar 3 (0 a 6); rivales mezclados 6 (3 a 9) | `runs_largo/ablaciones/parejas_espias/ablaciones.json` |
| Espías por posición, 0 a 0 | juntando 0,11 bits sobre la mejor carta (0,103 a 0,110), por posición 0,21. Mano: un solo gesto (lengua afuera, 100%). Segundo: boca a la izquierda 50,4% y ojos cerrados 49,6%, 0,0003 bits sobre la mejor carta y 0,0001 sobre el envido. Tercero: 0,71 bits, acierto 22,0 → 38,2%; boca a la izquierda es "a lo sumo un dos" 100%, labio mordido es tres o mejor 87%. Pie: 0,12 bits | `runs_largo/posiciones/parejas_espias.json` |
| Clave del pie en la pareja con espías | I(seña del pie; seña del segundo) 0,64 bits. Envido del pie en cuatro tramos: 0,13 bits con su seña suelta, 0,28 condicionando a la del segundo (igual para un rival que ve las dos); mejor carta 0,12 y 0,14. Tras ojos cerrados del segundo, labio mordido del pie es 27 o más el 99,8% | `respuesta`, `diccionario_segun_compañero`, `rival_ve_*` y `compañero_*` del pie en el mismo JSON |
| Espías corta, para comparar | 0,02 bits sobre la mejor carta juntando posiciones (*corta*) | `runs/parejas_espias/senas/diccionario.json` |
| Envido de la pareja con espías sin entenderse: espejo, `spy_prob: 0.5`, señas del compañero mezcladas con su distribución marginal, 1.000 duplicados | 39,1% (36,1 a 42,2), −0,155 por mano (−0,193 a −0,117): envido −0,074 (−0,106 a −0,041), cartas −0,038, truco no querido −0,010 (−0,021 a 0,001), mazo −0,033. Canta envido primero 39,2% (control 39,1%), acepta 35,0% (31,0%), gana el 44,1% de los envidos jugados (49,8%) | `runs_largo/comparaciones/espias_sin_entenderse.json` y `espias_espejo.json` (control: 49,4%, envido +0,005, IC −0,018 a 0,030) |
| Lo mismo con la IA con señas, `spy_prob: 0.2` | 32,5% (29,7 a 35,5), −0,212 por mano (−0,238 a −0,189): envido −0,042 (−0,061 a −0,024), cartas −0,027, truco no querido −0,020, mazo −0,124 | `runs_largo/comparaciones/senas_sin_entenderse.json` |
| Larga contra corta, 2.000 duplicados | con señas 51,1% (48,9 a 53,3), +0,016 por mano (−0,007 a 0,038); sin señas 50,9% (48,7 a 53,0), +0,028 (0,004 a 0,051); MCCFR 5 M contra 1 M de iteraciones 50,8% (48,6 a 53,0), +0,025 (0,007 a 0,043); PPO 1 contra 1 55,1% (52,9 a 57,3), +0,066 (0,051 a 0,080) | `runs_largo/comparaciones/*_largo_vs_corto.json` |
| Fuentes de puntos contra el heurístico, 2.000 duplicados | con señas 75,1% (73,2 a 77,0), +0,30 por mano (0,28 a 0,32): envido +0,19, cartas +0,11, truco no querido +0,26, mazo −0,25. Sin señas 76,7% (74,8 a 78,5), +0,36 (0,34 a 0,38): +0,18, +0,05, +0,34, −0,20. Espías 73,8% (71,8 a 75,6), +0,27: +0,13, +0,06, +0,30, −0,22 | `runs_largo/comparaciones/{senas,sin_senas,espias}_vs_clasico.json` |
| Comportamiento contra el heurístico | envido primero 60,8 · 71,1%, con menos de 25: 42,9 · 49,5%; truco 42,5 · 64,0%; no quiere truco 48,4 · 54,0%; no quiere envido 52,4 · 51,8%; mazo 20,4 · 12,8% (con señas · sin señas). Heurístico en esas dos mesas: envido primero 20,2 y 18,9%, con menos de 25: 8,9 y 8,2%, truco 31,2 y 25,1%, no quiere truco 72,0 y 68,3%, no quiere envido 77,0 y 76,1%, gana los envidos jugados 64,8 y 71,9% | mismos JSON, `equipo_a` y `equipo_b` |
| Ablaciones contra el heurístico, 1.000 duplicados | con señas: normal 76,2%, sin espiar 78,8% (espiar −2,6 pts, IC −5,4 a 0,2), ruido en vez de las señas del heurístico 78,2%, compañero mezclado 56,4%, gesto fijo 47,1%. Espías: 72,1% y 74,6% | `runs_largo/ablaciones_vs_clasico/*/ablaciones.json` |
| Con señas sin espiar contra el heurístico, `comparar.py` | 78,8% (77,0 a 80,5), +0,33 por mano | `runs_largo/comparaciones/senas_sin_espiar_vs_clasico.json` |
| Cara a cara con señas contra sin señas | 51,8% (49,6 a 53,9), +0,026 por mano (0,006 a 0,046): envido +0,071, cartas +0,024, truco no querido +0,009, mazo −0,078. Envido primero 23,2 contra 51,2%, con menos de 25: 31,7 contra 47,0%, gana los envidos jugados 65,4%, mazo 22,9 contra 11,9% | `runs_largo/comparaciones/senas_vs_sin_senas.json` |
| Heurístico con señas contra heurístico mudo | 67,7% (65,6 a 69,7), +0,15 por mano, toda la diferencia en truco no querido (+0,155); canta truco 46,9 contra 33,4%; el mudo rechaza el 81,8% | `runs_largo/comparaciones/clasico_vs_clasico_mudo.json` |
| MCCFR contra el heurístico, 1 contra 1 | 76,9% (75,0 a 78,7) con `evaluate.py --duplicado`; 76,5% (74,5 a 78,3) con `comparar.py`, +0,24 por mano: envido +0,16, cartas +0,16, truco no querido +0,16, mazo −0,25; envido primero 53,2%, con menos de 25: 43,4%; el heurístico no quiere el 80,7% | `runs_largo/cfr/heads_up_vs_heuristico.json` y `comparaciones/teoria_de_juegos_vs_clasico.json` |
| PPO 1 contra 1 (`ppo_duelo.yaml`) contra el heurístico | 83,5% (81,8 a 85,1) con `evaluate.py --duplicado`; 83,3% (81,6 a 84,9) con `comparar.py`, +0,33 por mano: envido +0,21, cartas +0,20, truco no querido +0,17, mazo −0,25; envido primero 57,7%, con menos de 25: 44,9%; el heurístico no quiere el 81,2%; mazo 23,3% | `runs_largo/duelo/vs_heuristico.json` y `comparaciones/duelo_vs_clasico.json` |
| PPO 1 contra 1 contra MCCFR | 54,0% (51,8 a 56,2), +0,044 por mano (0,028 a 0,060): envido +0,03, cartas +0,07, truco no querido −0,02, mazo −0,04; rechaza el 48,4% de los trucos, el MCCFR el 39,5% | `runs_largo/comparaciones/duelo_vs_teoria_de_juegos.json` |
| Liga Bradley-Terry de 9 jugadores, 400 partidos por cruce | IA largas +157 a +177 Elo, cortas +139 a +154, heurístico mudo −84 (−101 a −67), azar −323 (−350 a −302) | `runs_largo/liga/liga.json` |
| Liga 1 contra 1 | PPO +188 (161 a 218), MCCFR +152 (124 a 180), azar −338 | `runs_largo/liga_mano_a_mano/liga.json` |
| Cross-play entre 5 semillas de 800 iteraciones (*corta*) | self-play 70% (Wilson 68 a 72) contra el heurístico, cross-play 57% (55 a 59), señas mezcladas 60% (58 a 63); acuerdo de diccionarios 18% (azar 20%), 55% con la mejor permutación (azar 35%: la mejor permutación entre dos diccionarios independientes con las mismas frecuencias de gestos) | `crossplay.py` sobre `runs/`; los intervalos son los de `docs/img/crossplay_crossplay.png` |
| Controles sin bonus, sin auxiliar y sin ninguno (*corta*) | acierto 37 · 27 · 37% (principal corta 41%); escuchar 14 · 14 · 13 pts (principal corta 16) | `entrenar_controles.bat` |
| Diccionario de la principal corta (*corta*) | boca a la derecha anunciaba un ancho el 70% de las veces | `runs/parejas_senas/senas/diccionario.json` |

El "significado" de cada gesto se elige entre enunciados fijos (tiene un ancho; un siete bravo; un ancho o un siete bravo; su mejor carta es un tres; a lo sumo un dos; ni ancho ni siete bravo; 30 o más, 27 o más, menos de 20 y menos de 27 de envido). "Tres o mejor" de la tabla de espías es la suma de las tres primeras categorías de `carta`. La información que ve un rival que pesca las dos señas es

$$
I(S_{\text{pie}}, S_{\text{segundo}};\, H_{\text{pie}}) = I(S_{\text{segundo}};\, H_{\text{pie}}) + I(S_{\text{pie}};\, H_{\text{pie}} \mid S_{\text{segundo}})
$$

y como la seña del segundo no dice nada de la mano del pie, coincide con lo que entiende el compañero.

Lo que falta medir con las corridas largas:

- El cross-play entre semillas y los tres controles sin ayudas se entrenaron solo cortos.
- En la liga 1 contra 1 publicada, la IA de mano a mano corta y el MCCFR corto no entraron: `league.py` los identificaba por nombre (`duelo@final`, `cfr_heads_up`) y quedaban pisados por los largos. Ya no los pisa (al segundo modelo con el mismo nombre lo llama `duelo@final [runs]`), pero hay que volver a correr esa liga: borrar `runs_largo/liga_mano_a_mano/` y abrir `entrenar_todo.bat`, que saltea todo lo que ya tiene su archivo. Mientras tanto, la comparación larga contra corta está en `*_largo_vs_corto.json`.
- Por qué la pareja con espías no aprende a hacer un gesto fijo, si hacerlo no le cuesta partidos (señalar −3 pts, IC −6 a 0).

## Reproducirlo

Para reproducir las mediciones que no están en `entrenar_todo.bat` y las figuras del README (cada `figura_posiciones.py` tarda alrededor de un minuto; cada `comparar.py` de 1.000 partidos, unos minutos):

```bash
python scripts/figura_posiciones.py --checkpoint runs_largo/parejas_senas/last.pt --json runs_largo/posiciones/parejas_senas.json --titulo "IA con señas: qué quiere decir cada gesto según quién lo hace" --out docs/img/posiciones_parejas_senas.png
python scripts/figura_posiciones.py --checkpoint runs_largo/parejas_espias/last.pt --json runs_largo/posiciones/parejas_espias.json --titulo "Con espías: qué quiere decir cada gesto según quién lo hace" --out docs/img/posiciones_parejas_espias.png
python scripts/figura_posiciones.py --checkpoint runs_largo/parejas_senas/last.pt --marcador 15 15 --json runs_largo/posiciones/parejas_senas_15_a_15.json
python scripts/figura_posiciones.py --checkpoint runs_largo/parejas_senas/last.pt --zero-score-prob 0.3 --json runs_largo/posiciones/parejas_senas_marcador_sorteado.json
python scripts/comparar.py --a ppo:runs_largo/parejas_espias/last.pt --b ppo:runs_largo/parejas_espias/last.pt --spy 0.5 --matches 1000 --workers 2 --json runs_largo/comparaciones/espias_espejo.json
python scripts/comparar.py --a ppo:runs_largo/parejas_espias/last.pt --b ppo:runs_largo/parejas_espias/last.pt --spy 0.5 --matches 1000 --workers 2 --ruido '{"partner_a": true, "dist_a": [0.022, 0, 0, 0.2306, 0.2717, 0.25, 0.2256, 0]}' --json runs_largo/comparaciones/espias_sin_entenderse.json
python scripts/comparar.py --a ppo:runs_largo/parejas_senas/last.pt --b ppo:runs_largo/parejas_senas/last.pt --matches 1000 --workers 2 --ruido '{"partner_a": true, "dist_a": [0.1359, 0.2149, 0.1141, 0.1319, 0.0876, 0.039, 0.2399, 0.0367]}' --json runs_largo/comparaciones/senas_sin_entenderse.json
python scripts/figuras_readme.py ablaciones --json runs_largo/ablaciones/parejas_senas/ablaciones.json runs_largo/ablaciones/parejas_espias/ablaciones.json --nombres "IA con señas" "IA con espías" --out docs/img/ablaciones.png
python scripts/figuras_readme.py liga --json runs_largo/liga/liga.json --out docs/img/liga.png
python scripts/figuras_readme.py crossplay --json runs/crossplay/crossplay.json --out docs/img/crossplay_crossplay.png
python scripts/figuras_readme.py diccionario --json runs_experimentos/parejas_sin_sesgos/senas/diccionario.json --titulo "Qué anuncia cada gesto · pareja sin ninguna de las dos ayudas" --out docs/img/diccionario_parejas_sin_sesgos.png
python scripts/figura_fuentes.py --json runs_largo/comparaciones/senas_vs_clasico.json runs_largo/comparaciones/sin_senas_vs_clasico.json runs_largo/comparaciones/espias_vs_clasico.json --nombres "IA con señas" "IA sin señas" "IA con espías" --titulo "De dónde sacan los puntos las IA contra el jugador clásico" --out docs/img/fuentes_vs_clasico.png
python scripts/figura_fuentes.py --json runs_largo/comparaciones/duelo_vs_clasico.json runs_largo/comparaciones/teoria_de_juegos_vs_clasico.json --nombres "IA de mano a mano" "Bot de teoría de juegos" --titulo "Mano a mano contra el jugador clásico" --out docs/img/fuentes_mano_a_mano.png
```

`dist_a` es la distribución de gestos de esa pareja (`marginal_a` en su `ablaciones.json`): las señas del compañero se reemplazan por un gesto sorteado con esas frecuencias, así que llegan con el aspecto de siempre pero sin información. `comparar.py` cuenta como "mentira" un envido cantado con menos de 25 o un truco cantado sin ninguna carta mejor que un dos entre las que le quedan. Las fuentes de puntos son exactas: envido, mano ganada con las cartas (con o sin truco), truco no querido y mazo suman los puntos de cada mano.

Los comandos de la tabla de probabilidad de ganar y de los finales de partido de la conclusión 7 del README están en [Recompensa por partido](#recompensa-por-partido).

## Correrlo

```bash
git clone https://github.com/francataldi/truco-senas && cd truco-senas
pip install -e ".[dev,demo]"
python -m pytest -q
```

| Qué | Comando |
|---|---|
| Jugar por terminal | `python scripts/play.py` |
| Entrenar en CPU, prueba rápida | `python scripts/train_ppo.py --config configs/ppo_cpu.yaml` |
| Entrenar la corrida principal | `python scripts/train_ppo.py --config configs/ppo_principal.yaml` |
| Analizar el diccionario de señas | `python scripts/analyze_signals.py --checkpoint runs/parejas_senas/last.pt` |
| Comparar dos bots y ver de dónde saca los puntos cada uno | `python scripts/comparar.py --a ppo:runs/parejas_senas/last.pt --b heuristic` |
| Entrenar todo largo y explicar quién le gana a quién, en `runs_largo/`: la IA con señas, la de mano a mano, la sin señas, la con espías y el bot de teoría de juegos con 5 millones de repartos, y después diccionarios, mediciones contra el clásico, ablaciones, comparaciones de puntos, figuras, ligas y reporte. Cada IA en pareja (12.000 iteraciones) tarda entre 3 horas 45 y 5 horas 30, la de mano a mano (6.000 iteraciones) 1 hora 20, y el total cerca de un día. Las comparaciones larga contra corta y la liga usan las corridas de `entrenar_principales.bat`. Si un paso falla se detiene; al volver a abrirlo, los entrenamientos a medias siguen desde su último checkpoint, los terminados no se vuelven a lanzar y lo que ya tiene su archivo se saltea | `entrenar_todo.bat` |
| Las corridas cortas, en `runs/`: la IA con señas, la sin señas y la con espías (3.000 iteraciones con red de 512, 1 hora 45 cada una), la IA de mano a mano corta (1.500 iteraciones, sin cronometrar), el bot de teoría de juegos con un millón de repartos (sin cronometrar) y los diccionarios de las dos que hacen señas. Retoma igual que `entrenar_todo.bat` | `entrenar_principales.bat` |
| Los tres controles cortos, en `runs_experimentos/`: sin bonus, sin cabeza auxiliar y sin ninguno (1 hora 45 cada uno), sus diccionarios, las ablaciones con partidos duplicados de ellos y de la principal corta, y el reporte con la figura del README. El análisis no está cronometrado. Necesita antes `entrenar_principales.bat`. Retoma igual que `entrenar_todo.bat` | `entrenar_controles.bat` |
| Cross-play: 5 parejas con semillas distintas, de 800 iteraciones con red de 256, en `runs/semillas/` (unos 16 minutos cada una, 1 hora 20 en total), el cruce de compañeros en `runs/crossplay/` y el reporte con la figura del README en `runs/reporte/`. El cruce y el reporte no están cronometrados. Retoma igual que `entrenar_todo.bat` | `entrenar_semillas.bat` |
| Los experimentos de la auditoría, en `runs_experimentos/`: la recompensa por partido con su control, un explotador entrenado solo contra cada IA larga, el bot de teoría de juegos y el clásico, 3 parejas con señas simultáneas, el barrido de espionaje (6 valores por 3 semillas), el análisis del barrido y la tabla de explotabilidad. Cada experimento se mide apenas termina de entrenar, así que si la noche no alcanza, lo primero que queda listo es la recompensa por partido con sus mediciones; volver a abrirlo sigue desde donde quedó. Necesita antes `entrenar_todo.bat`, porque usa los modelos de `runs_largo/`. Unas 13 horas y media: 2 horas 45 la recompensa por partido, 4 horas 25 los explotadores, 48 minutos las señas simultáneas, 4 horas 48 el barrido y menos de una hora las mediciones (ver [Señas simultáneas, barrido de espías y explotabilidad](#señas-simultáneas-barrido-de-espías-y-explotabilidad)). Retoma igual que `entrenar_todo.bat` | `entrenar_experimentos.bat` |
| Que Windows no se suspenda mientras algo corre, sin tocar la configuración de energía, hasta que aparezca un archivo o pasen unas horas (`--hasta`, `--horas`). Los bats largos ya lo abren solos, minimizado, y esa ventana se cierra sola cuando terminan | `mantener_despierta.bat` |
| Demo local con servidor, con los modelos de `runs_largo/` si existe esa carpeta y si no con los de `runs/` | `demo.bat` |
| Demo local con servidor | `python scripts/serve.py --open` |
| Armar la demo estática para GitHub Pages con las corridas largas, en segundos. Si los diccionarios de `runs_largo/` son de antes del análisis por lugar en la ronda (no tienen el campo `por_posicion`), primero hay que rehacerlos: `analyze_signals.py` reescribe `senas/diccionario.json` y tarda unos minutos por IA. `entrenar_todo.bat` no lo hace solo porque saltea los diccionarios que ya existen | `python scripts/analyze_signals.py --checkpoint runs_largo/parejas_senas/last.pt`<br>`python scripts/analyze_signals.py --checkpoint runs_largo/parejas_espias/last.pt`<br>`python scripts/evaluate.py --a ppo:runs_experimentos/partido/duelo_partido/last.pt --players 2 --matches 2000 --duplicado --json runs_experimentos/partido/duelo_partido/vs_heuristico.json`<br>`python scripts/build_web.py --runs runs_largo --cfr runs_largo/cfr/heads_up.npz --duelo runs_experimentos/partido/duelo_partido` |

Los `.bat` son para Windows y encuentran solos un Python con torch y CUDA (`scripts/buscar_python.bat`). `demo.bat` y `mantener_despierta.bat` no lo necesitan: si no lo hay, usan el `python` que esté en el PATH. Cada línea es un comando de Python que corre igual en Linux o macOS cambiando `\` por `/`.

## Qué hay en el repo

```
truco/                  motor: cartas, reglas, mano y partida, codificación, máscara de acciones
truco/web/              frontend de la demo: HTML, CSS y JS sin build, con las cartas dibujadas en SVG
agents/
  heuristic.py          jugador clásico con las señas de siempre del truco
  ppo/                  red, rollouts en paralelo, PPO, agente, versión numpy sin torch y exportación a ONNX
  cfr.py                MCCFR con abstracción compacta y tabla en memoria compartida
  arena.py              manos y partidos entre bots, con partidos duplicados y señas con ruido
  behavior.py           fuentes de puntos y comportamiento de cada bot
  equity.py             tabla de probabilidad de ganar desde cada marcador
  simulate.py           muchas manos a la vez con la red evaluada por lotes
  finales.py            decisiones y partidos ganados desde marcadores fijos
  signal_analysis.py    diccionario de señas, información mutua y acierto
  ablations.py, crossplay.py, league.py, ratings.py   ablaciones, cross-play, liga y Bradley-Terry
  report.py, plots.py   reporte de las corridas y gráficos
  stats.py              intervalos de Wilson y bootstrap
  registry.py, base.py  armar un bot desde su nombre (ppo:, cfr:, heuristic) y la clase base
demo/                   servicio de partidas, mente del agente y diccionarios, FastAPI y backend para Pyodide
scripts/
  train_ppo.py, train_seeds.py, train_cfr.py          entrenar la red, varias semillas y el bot de teoría de juegos
  evaluate.py, comparar.py                            partidos contra otro bot y de dónde sale cada punto
  ablations.py, crossplay.py, league.py, report.py    ablaciones, cross-play, liga y reporte
  analyze_signals.py, figura_posiciones.py            diccionario de señas y señas por lugar en la ronda
  equity.py, medir_finales.py                         probabilidad de ganar y finales de partido
  barrido_espias.py, explotabilidad.py                análisis del barrido de espías y tabla de explotabilidad
  figura_fuentes.py, figuras_readme.py                figuras del README
  play.py, serve.py, build_web.py, export_onnx.py     jugar por terminal, servir y publicar la demo, exportar a ONNX
  mantener_despierta.py, buscar_python.bat            que Windows no se suspenda y encontrar Python desde los .bat
configs/                corridas cortas y largas, controles, semillas, mano a mano, recompensa por partido,
                        explotadores, prueba en CPU y las dos tablas de probabilidad de ganar
docs/                   demo publicada en GitHub Pages e imágenes del README
tests/                  242 tests en 23 archivos, también en CI sobre Ubuntu y Windows
entrenar_todo.bat       corridas largas y todas sus mediciones
entrenar_principales.bat, entrenar_controles.bat, entrenar_semillas.bat   corridas cortas, controles y cross-play
entrenar_experimentos.bat                           recompensa por partido, explotadores, señas simultáneas y barrido
demo.bat, mantener_despierta.bat                    demo local y Windows despierto
```

## Experimentos y finales de partido

### Recompensa por partido

La recompensa de siempre es la diferencia de puntos de la mano, pero lo que se mide es cuántos partidos se ganan, y nadie le dice a la red que el partido termina a 30. Con el rival en 29, cualquier punto que se le dé termina el partido: un "no quiero", un envido rechazado o irse al mazo es perder. Con `reward_mode: partido` la recompensa pasa a ser el cambio en la probabilidad de ganar el partido, como las tablas de equity del backgammon:

$$
r = \frac{k}{c}\,\Big[\,W\big(a + x,\; b + y,\; \lnot m\big) \;-\; W\big(a,\; b,\; m\big)\Big]
$$

Acá a y b son los puntos del equipo y del rival al empezar la mano, x e y los que saca cada uno en la mano, m dice si el equipo es mano, k es `equity_scale` (27) y c es `reward_scale` (4). W vale 1 si el equipo llegó a 30 y 0 si llegó el rival. El modo `puntos` sigue siendo el de siempre y es el que viene por defecto.

**Cómo se estima la tabla.** Para cada marcador se juegan 3.000 manos de la IA contra sí misma y se anota cuántos puntos saca cada equipo. Después se resuelve desde los marcadores altos hacia los bajos:

$$
W(a, b, m) = \mathbb{E}\Big[\,W\big(a + x,\; b + y,\; \lnot m\big)\Big]
$$

La recursión está bien fundada porque cada mano reparte al menos un punto. Se usa el mismo motor que en el partido: la mano se corta apenas un equipo llega a 30 y la falta envido vale lo que le falta al que va ganando, con el marcador de verdad. En el partido (`agents/arena.py`) el mano rota de asiento en asiento, así que el equipo mano cambia en cada mano. Con parámetros compartidos y observación relativa da igual qué asiento del equipo sea mano, y alcanza con simular los 900 marcadores con un equipo mano, porque el otro lado sale por simetría:

$$
W(a, b, \text{pie}) = 1 - W(b, a, \text{mano})
$$

El error típico sale de rehacer toda la tabla con 200 remuestreos de Poisson de las manos de cada marcador. En parejas da 0,14 puntos porcentuales en promedio y 0,9 como máximo, y en mano a mano 0,13 y 1,0. La tabla salió monótona (más puntos propios nunca bajan W) sin necesitar la corrección monótona que el script aplica si hace falta. Tardó 8 minutos y medio en parejas y casi 4 en mano a mano, con 2 procesos. La figura `docs/img/probabilidad_de_ganar.png` muestra la de parejas.

Qué dice la tabla de parejas (promedio entre ser mano y ser pie): a 0 a 0, 49,9% siendo mano. Con el rival en 29, el que va 10 gana menos del 0,1% de las veces; el que va 25, 6,8%; el que va 27, 18,6%, y el que va 28, 24,7%. En 29 a 29 gana el 52,7% siendo mano. O sea que yendo 10 contra 29 el partido ya está perdido haga lo que haga, y no querer el truco ahí no cambia casi nada; donde pesa es de 25 para arriba. Jugar partidos enteros desde 27 a 29 confirma la tabla: la IA con señas gana 18,4% (entre 17,4% y 19,5%) y la tabla dice 18,6%; la IA de mano a mano gana 15,5% (entre 14,6% y 16,6%) y la tabla dice 15,0%.

**Por qué no cambia lo que conviene hacer.** En un partido entero los términos se cancelan de a pares y la suma da:

$$
\sum_{\text{manos}} r = \frac{k}{c}\,\Big[\,\mathbb{1}_{\text{ganó}} - W(0, 0, m_0)\Big]
$$

Maximizar la suma es maximizar la probabilidad de ganar: es una recompensa de forma basada en potencial (Ng, Harada y Russell, 1999, *Policy invariance under reward transformations*) con W como potencial. Como el entrenamiento sigue siendo mano por mano, W después de la mano hace de valor del resto del partido. La tabla queda fija: se estima una vez con la política inicial y no se vuelve a estimar mientras entrena.

**La escala, 27.** Con los marcadores sorteados como en el entrenamiento (30% en 0 a 0), en 20.000 manos de cada IA contra sí misma, el desvío de la diferencia de puntos de la mano dividido por el desvío del cambio de W da 27,6 en parejas (bootstrap 26,6 a 28,4) y 27,1 en mano a mano (26,0 a 28,1). Con 27, la recompensa tiene la misma magnitud que en el modo puntos: la cabeza de valor arranca en su escala y `value_coef` pesa lo mismo (las ventajas igual se normalizan en cada lote). Dicho en criollo, ganar el partido vale unos 27 puntos de mano. El valor de la red por `reward_scale` queda en "puntos equivalentes" (27 veces el cambio esperado de W), así que si se carga en la demo un modelo entrenado así, el medidor de "Puntos que espera sacar" queda en la misma escala aunque cambie de significado.

**El experimento.** Son cuatro corridas de 2.000 iteraciones que arrancan de los modelos largos con `init_from`, que carga los pesos sin el optimizador (si ya hay un `state.pt` en la carpeta, retomar tiene prioridad). Las cuatro usan la misma semilla y un paso de aprendizaje que baja de 1·10⁻⁴ a 2·10⁻⁵, porque parten de modelos ya entrenados. Lo único que cambia es la recompensa:

| Config | Arranca de | Recompensa | Duración estimada |
|---|---|---|---|
| `configs/ppo_principal_partido.yaml` | `runs_largo/parejas_senas/last.pt` | partido | 55 minutos |
| `configs/ppo_principal_puntos_control.yaml` | `runs_largo/parejas_senas/last.pt` | puntos (control) | 55 minutos |
| `configs/ppo_duelo_partido.yaml` | `runs_largo/duelo/last.pt` | partido | 27 minutos |
| `configs/ppo_duelo_puntos_control.yaml` | `runs_largo/duelo/last.pt` | puntos (control) | 27 minutos |

Las duraciones son proporcionales a las de las corridas largas en la misma PC (12.000 iteraciones de parejas en 5 horas y media, 6.000 de mano a mano en 1 hora 20).

```bash
python scripts/equity.py --politica ppo:runs_largo/parejas_senas/last.pt --manos 3000 --conteos runs_largo/equity/conteos_parejas.npz --out configs/probabilidad_ganar_parejas.json --figura docs/img/probabilidad_de_ganar.png
python scripts/equity.py --politica ppo:runs_largo/duelo/last.pt --manos 3000 --conteos runs_largo/equity/conteos_mano_a_mano.npz --out configs/probabilidad_ganar_mano_a_mano.json
python scripts/train_ppo.py --config configs/ppo_principal_partido.yaml
python scripts/train_ppo.py --config configs/ppo_principal_puntos_control.yaml
python scripts/train_ppo.py --config configs/ppo_duelo_partido.yaml
python scripts/train_ppo.py --config configs/ppo_duelo_puntos_control.yaml
python scripts/comparar.py --a ppo:runs_experimentos/partido/parejas_partido/last.pt --b ppo:runs_experimentos/partido/parejas_puntos/last.pt --matches 2000 --workers 5 --json runs_experimentos/partido/parejas_partido_vs_control.json
python scripts/comparar.py --a ppo:runs_experimentos/partido/duelo_partido/last.pt --b ppo:runs_experimentos/partido/duelo_puntos/last.pt --players 2 --matches 2000 --workers 5 --json runs_experimentos/partido/duelo_partido_vs_control.json
python scripts/comparar.py --a ppo:runs_experimentos/partido/parejas_partido/last.pt --matches 2000 --workers 5 --json runs_experimentos/partido/parejas_partido/vs_clasico.json
python scripts/medir_finales.py --agente ppo:runs_experimentos/partido/parejas_partido/last.pt --rival ppo:runs_largo/parejas_senas/last.pt --tabla configs/probabilidad_ganar_parejas.json --workers 5 --json runs_experimentos/partido/parejas_partido/finales_vs_original.json
```

Las dos últimas líneas se repiten para los otros tres modelos (en mano a mano, con `--players 2` en `comparar.py` y la tabla de mano a mano). Con todo eso medido, `python scripts/resumen_partido.py` junta los resultados en `runs_experimentos/partido/resumen.md`, de donde sale lo que sigue: cada tasa con su intervalo, la diferencia entre la entrenada por partido y su control en puntos porcentuales, y el aviso de que cada condición es una sola semilla. `entrenar_experimentos.bat` lo corre al final del paso 5. `--conteos` guarda las manos simuladas: si el archivo existe, el script rehace la tabla sin volver a jugar.

**Resultado: ayuda en el final, no en el partido entero.** Son cinco semillas de cada condición. La 0 es la de las cuatro corridas de arriba; las otras cuatro repiten todo cambiando `--seed`. Cada semilla cuenta como un dato: media de las cinco e intervalo t al 95%, y la diferencia se calcula semilla por semilla.

| Medida | Entrenada por partido | Control por puntos | Diferencia (puntos porcentuales) |
|---|---|---|---|
| IA con señas · no quiere el truco yendo 27 a 29 | 27,8% (entre 24,1% y 31,5%) | 43,8% (entre 43,1% y 44,6%) | −16,0 (entre −20,3 y −11,7) |
| IA con señas · gana desde 27 a 29 contra la original | 20,3% (entre 19,9% y 20,7%) | 18,1% (entre 17,4% y 18,8%) | +2,1 (entre +1,2 y +3,1) |
| IA con señas · gana contra el clásico | 72,6% (entre 69,7% y 75,5%) | 75,5% (entre 72,5% y 78,4%) | −2,9 (entre −8,5 y +2,7) |
| IA con señas · gana una contra la otra | 49,5% (entre 48,5% y 50,4%) | el resto | |
| IA de mano a mano · no quiere el truco yendo 27 a 29 | 28,5% (entre 17,7% y 39,2%) | 53,9% (entre 43,9% y 63,9%) | −25,4 (entre −39,1 y −11,7) |
| IA de mano a mano · gana desde 27 a 29 contra la original | 17,5% (entre 16,8% y 18,1%) | 16,0% (entre 15,1% y 16,9%) | +1,5 (entre +0,7 y +2,3) |
| IA de mano a mano · gana contra el clásico | 84,5% (entre 81,7% y 87,2%) | 85,4% (entre 84,2% y 86,6%) | −1,0 (entre −3,1 y +1,2) |
| IA de mano a mano · gana una contra la otra | 52,8% (entre 51,2% y 54,4%) | el resto | |

Yendo 27 a 29, la entrenada por partido rechaza menos el truco y gana más partidos que su control en las cinco semillas, tanto en parejas como en mano a mano. Jugando partidos completos una contra la otra, la de parejas empata y la de mano a mano gana por poco. Contra el clásico no se mide una diferencia.

Dos límites. Las cinco semillas arrancan del mismo modelo largo, así que miden el azar de estas 2.000 iteraciones y no el de entrenar todo de cero. Y son varias comparaciones a la vez sin corregir por eso.

Para repetir otra semilla se agrega `--seed N` a los cuatro entrenamientos, con otra carpeta en `--out`. `entrenar_experimentos.bat` corre solo la 0.

**El detalle por marcador, solo de la semilla 0.** De acá hasta el final de las tablas los intervalos miden solo el azar de los partidos jugados, no el del entrenamiento.

#### Lo que usa la demo

La demo publicada juega de mano a mano con `runs_experimentos/partido/duelo_partido` (semilla 0) y con dos cambios que no necesitan entrenar:

- **Marcador a 15.** `encode` divide los puntos por el objetivo del partido, y la red solo vio partidos a 30: a 15, un 10 a 10 le llegaba como 20 a 20. Con `target=30`, `PolicyAgent.observe` le suma 15 a cada marcador, que es el mismo juego: lo que falta y lo que vale la falta envido no cambian (`tests/test_encoding.py`).
- **No regalar el partido.** `TrucoHand.conceding_action` dice qué jugada (mazo o no quiero) le da el partido al rival en el acto, y con `never_concedes` la red no la puede elegir. Querer o jugar una carta nunca es peor. Solo lo activa la demo (`demo/catalog.py`): las mediciones de este documento son sin esa regla.

| A 15, contra la IA de mano a mano que estaba en la demo | Gana |
|---|---|
| La misma red con los dos cambios (10.000 partidos) | 53,9% (52,9 a 54,9) |
| Lo que juega la demo: modelo entrenado por partido y los dos cambios (8.000 partidos) | 56,2% (55,1 a 57,3) |

En la primera fila, 30,6 de cada 100 partidos terminaron con la red anterior entregando el partido con un no quiero o yéndose al mazo.

#### Una contra la otra

- IA con señas: la entrenada por partido le gana a su control por puntos el 49,9% (entre 47,7% y 52,0%) de 2.000 partidos duplicados. Por mano le saca −0,05 puntos (entre −0,07 y −0,03).
- IA de mano a mano: la entrenada por partido le gana a su control por puntos el 52,3% (entre 50,1% y 54,5%) de 2.000 partidos duplicados. Por mano le saca −0,08 puntos (entre −0,11 y −0,06).

#### Contra el jugador clásico

| Bot | Entrenada por partido | Control por puntos | Diferencia |
|---|---|---|---|
| IA con señas | 73,0% (entre 71,0% y 74,9%) | 75,8% (entre 73,9% y 77,6%) | −2,9 puntos porcentuales (entre −5,5 y −0,1) |
| IA de mano a mano | 86,9% (entre 85,3% y 88,3%) | 87,0% (entre 85,4% y 88,4%) | −0,1 puntos porcentuales (entre −2,2 y +2,0) |

Las dos se miden con los mismos repartos, así que el intervalo de la diferencia, que las trata como muestras independientes, queda algo más ancho de lo necesario.

#### Finales de partido

IA con señas, contra la original, en la primera mano desde cada marcador:

| Marcador · qué hace el equipo que mira | Entrenada por partido | Control por puntos | Diferencia |
|---|---|---|---|
| 0 a 0 · no quiere el truco | 45,1% (entre 44,2% y 46,0%) | 46,4% (entre 45,5% y 47,4%) | −1,3 puntos porcentuales (entre −2,6 y −0,0) |
| 0 a 0 · no quiere el envido | 51,3% (entre 50,3% y 52,2%) | 56,6% (entre 55,6% y 57,6%) | −5,3 puntos porcentuales (entre −6,7 y −4,0) |
| 0 a 0 · se va al mazo, por turno | 5,8% (entre 5,6% y 5,9%) | 7,1% (entre 6,9% y 7,2%) | −1,3 puntos porcentuales (entre −1,6 y −1,1) |
| 0 a 0 · gana el partido contra la original | 52,8% (entre 51,4% y 54,2%) | 50,6% (entre 49,2% y 52,0%) | +2,2 puntos porcentuales (entre +0,3 y +4,2) |
| 10 a 29 · no quiere el truco | 16,6% (entre 15,8% y 17,4%) | 44,9% (entre 43,8% y 45,9%) | −28,2 puntos porcentuales (entre −29,6 y −26,9) |
| 10 a 29 · no quiere el envido | 0,1% (entre 0,0% y 0,1%) | 7,8% (entre 7,3% y 8,2%) | −7,7 puntos porcentuales (entre −8,2 y −7,2) |
| 10 a 29 · se va al mazo, por turno | 1,4% (entre 1,3% y 1,5%) | 2,9% (entre 2,8% y 3,1%) | −1,6 puntos porcentuales (entre −1,8 y −1,4) |
| 10 a 29 · gana el partido contra la original | 0,0% (entre 0,0% y 0,1%) | 0,0% (entre 0,0% y 0,1%) | +0,0 puntos porcentuales (entre −0,1 y +0,1) |
| 29 a 29 · no quiere el truco | 1,6% (entre 0,8% y 3,2%) | 0,5% (entre 0,1% y 1,8%) | +1,1 puntos porcentuales (entre −0,4 y +2,8) |
| 29 a 29 · no quiere el envido | 11,9% (entre 11,4% y 12,4%) | 6,0% (entre 5,6% y 6,4%) | +5,9 puntos porcentuales (entre +5,3 y +6,6) |
| 29 a 29 · se va al mazo, por turno | 6,5% (entre 6,2% y 6,9%) | 1,6% (entre 1,5% y 1,8%) | +4,9 puntos porcentuales (entre +4,5 y +5,3) |
| 29 a 29 · gana el partido contra la original | 48,2% (entre 46,8% y 49,6%) | 50,0% (entre 48,6% y 51,4%) | −1,8 puntos porcentuales (entre −3,8 y +0,1) |
| 29 a 10 · no quiere el truco | 47,7% (entre 46,6% y 48,9%) | 39,2% (entre 38,1% y 40,4%) | +8,5 puntos porcentuales (entre +6,9 y +10,1) |
| 29 a 10 · no quiere el envido | 26,4% (entre 25,8% y 27,0%) | 7,0% (entre 6,6% y 7,4%) | +19,4 puntos porcentuales (entre +18,7 y +20,1) |
| 29 a 10 · se va al mazo, por turno | 7,5% (entre 7,3% y 7,8%) | 3,6% (entre 3,5% y 3,8%) | +3,9 puntos porcentuales (entre +3,6 y +4,2) |
| 29 a 10 · gana el partido contra la original | 100,0% (entre 99,9% y 100,0%) | 100,0% (entre 99,9% y 100,0%) | −0,0 puntos porcentuales (entre −0,1 y +0,1) |
| 27 a 29 · no quiere el truco | 30,1% (entre 29,1% y 31,1%) | 43,0% (entre 41,9% y 44,1%) | −12,9 puntos porcentuales (entre −14,3 y −11,4) |
| 27 a 29 · no quiere el envido | 6,8% (entre 6,4% y 7,2%) | 6,0% (entre 5,6% y 6,4%) | +0,8 puntos porcentuales (entre +0,3 y +1,4) |
| 27 a 29 · se va al mazo, por turno | 3,5% (entre 3,3% y 3,6%) | 3,1% (entre 2,9% y 3,2%) | +0,4 puntos porcentuales (entre +0,2 y +0,6) |
| 27 a 29 · gana el partido contra la original | 19,9% (entre 18,8% y 21,1%) | 18,9% (entre 17,9% y 20,0%) | +1,0 puntos porcentuales (entre −0,5 y +2,5) |

IA de mano a mano, contra la original, en la primera mano desde cada marcador:

| Marcador · qué hace el equipo que mira | Entrenada por partido | Control por puntos | Diferencia |
|---|---|---|---|
| 0 a 0 · no quiere el truco | 40,5% (entre 39,4% y 41,7%) | 51,6% (entre 50,5% y 52,8%) | −11,1 puntos porcentuales (entre −12,8 y −9,5) |
| 0 a 0 · no quiere el envido | 53,8% (entre 52,8% y 54,7%) | 53,5% (entre 52,5% y 54,4%) | +0,3 puntos porcentuales (entre −1,0 y +1,6) |
| 0 a 0 · se va al mazo, por turno | 10,6% (entre 10,3% y 10,8%) | 8,9% (entre 8,7% y 9,1%) | +1,7 puntos porcentuales (entre +1,4 y +2,0) |
| 0 a 0 · gana el partido contra la original | 53,9% (entre 52,5% y 55,3%) | 51,8% (entre 50,4% y 53,1%) | +2,2 puntos porcentuales (entre +0,2 y +4,1) |
| 10 a 29 · no quiere el truco | 34,2% (entre 32,8% y 35,6%) | 56,8% (entre 55,5% y 58,1%) | −22,6 puntos porcentuales (entre −24,5 y −20,6) |
| 10 a 29 · no quiere el envido | 0,0% (entre 0,0% y 0,0%) | 7,3% (entre 6,9% y 7,8%) | −7,3 puntos porcentuales (entre −7,8 y −6,9) |
| 10 a 29 · se va al mazo, por turno | 6,0% (entre 5,7% y 6,2%) | 4,9% (entre 4,7% y 5,1%) | +1,1 puntos porcentuales (entre +0,8 y +1,4) |
| 10 a 29 · gana el partido contra la original | 0,0% (entre 0,0% y 0,1%) | 0,0% (entre 0,0% y 0,1%) | +0,0 puntos porcentuales (entre −0,1 y +0,1) |
| 29 a 29 · no quiere el truco | 50,0% (entre 9,4% y 90,5%) | 11,1% (entre 2,0% y 43,5%) | +38,9 puntos porcentuales (entre −13,0 y +80,5) |
| 29 a 29 · no quiere el envido | 13,3% (entre 12,7% y 13,9%) | 5,3% (entre 4,9% y 5,7%) | +8,0 puntos porcentuales (entre +7,3 y +8,7) |
| 29 a 29 · se va al mazo, por turno | 4,8% (entre 4,5% y 5,2%) | 6,7% (entre 6,3% y 7,2%) | −1,9 puntos porcentuales (entre −2,5 y −1,4) |
| 29 a 29 · gana el partido contra la original | 49,3% (entre 47,9% y 50,7%) | 49,7% (entre 48,3% y 51,1%) | −0,4 puntos porcentuales (entre −2,3 y +1,6) |
| 29 a 10 · no quiere el truco | 31,5% (entre 30,0% y 33,0%) | 55,3% (entre 53,7% y 56,8%) | −23,8 puntos porcentuales (entre −25,9 y −21,6) |
| 29 a 10 · no quiere el envido | 28,8% (entre 28,1% y 29,5%) | 3,2% (entre 2,9% y 3,5%) | +25,6 puntos porcentuales (entre +24,8 y +26,4) |
| 29 a 10 · se va al mazo, por turno | 15,9% (entre 15,5% y 16,2%) | 5,6% (entre 5,4% y 5,8%) | +10,3 puntos porcentuales (entre +9,8 y +10,7) |
| 29 a 10 · gana el partido contra la original | 100,0% (entre 99,9% y 100,0%) | 100,0% (entre 99,9% y 100,0%) | +0,0 puntos porcentuales (entre −0,1 y +0,1) |
| 27 a 29 · no quiere el truco | 41,3% (entre 39,9% y 42,6%) | 53,2% (entre 51,9% y 54,6%) | −12,0 puntos porcentuales (entre −13,9 y −10,1) |
| 27 a 29 · no quiere el envido | 6,6% (entre 6,2% y 7,1%) | 5,3% (entre 4,9% y 5,7%) | +1,4 puntos porcentuales (entre +0,8 y +1,9) |
| 27 a 29 · se va al mazo, por turno | 4,6% (entre 4,4% y 4,8%) | 5,7% (entre 5,5% y 5,9%) | −1,1 puntos porcentuales (entre −1,4 y −0,8) |
| 27 a 29 · gana el partido contra la original | 17,2% (entre 16,2% y 18,3%) | 16,5% (entre 15,5% y 17,5%) | +0,7 puntos porcentuales (entre −0,8 y +2,2) |

**Los finales de partido de los modelos largos, sin este entrenamiento.** `medir_finales.py` juega cada bot contra sí mismo desde marcadores fijos, con 20.000 manos sueltas y 5.000 partidos por marcador. Se mira al equipo del primer número del marcador: el que va abajo o empatado, salvo en "va 29, el rival 10", que va arriba. En los empates se cuentan los dos equipos. Las decisiones se cuentan en la primera mano desde el marcador. Entre paréntesis va el intervalo de Wilson al 95%.

| Bot · qué hace el equipo que mira | 0 a 0 | Va 10, el rival 29 | Va 27, el rival 29 | 29 a 29 | Va 29, el rival 10 |
|---|---|---|---|---|---|
| IA con señas · no quiere el truco | 45,9% (45,2 a 46,5) | 44,3% (43,2 a 45,4) | 42,9% (41,8 a 44,0) | 0,6% (0,2 a 1,4) | 41,1% (40,0 a 42,3) |
| IA con señas · no quiere el envido | 53,8% (53,1 a 54,5) | 6,4% (6,0 a 6,9) | 6,1% (5,7 a 6,5) | 5,9% (5,6 a 6,2) | 7,2% (6,8 a 7,6) |
| IA con señas · se va al mazo, por turno | 6,5% (6,4 a 6,6) | 2,8% (2,7 a 3,0) | 3,0% (2,9 a 3,2) | 3,2% (3,0 a 3,4) | 3,9% (3,7 a 4,0) |
| IA con espías · no quiere el truco | 43,8% (43,2 a 44,4) | 40,9% (39,9 a 41,9) | 41,9% (40,8 a 42,9) | 0,0% (0,0 a 0,4) | 41,1% (40,0 a 42,2) |
| IA con espías · no quiere el envido | 54,3% (53,6 a 55,0) | 7,6% (7,1 a 8,0) | 7,2% (6,8 a 7,6) | 7,0% (6,7 a 7,3) | 5,0% (4,7 a 5,4) |
| IA con espías · se va al mazo, por turno | 6,3% (6,2 a 6,4) | 2,6% (2,5 a 2,8) | 2,9% (2,7 a 3,0) | 3,5% (3,3 a 3,7) | 2,9% (2,8 a 3,0) |
| IA sin señas · no quiere el truco | 51,2% (50,7 a 51,8) | 49,7% (48,5 a 50,8) | 48,2% (47,1 a 49,3) | 1,2% (0,6 a 2,2) | 46,5% (45,4 a 47,5) |
| IA sin señas · no quiere el envido | 55,8% (55,1 a 56,4) | 1,9% (1,7 a 2,1) | 1,7% (1,5 a 1,9) | 1,6% (1,5 a 1,8) | 1,6% (1,5 a 1,8) |
| IA sin señas · se va al mazo, por turno | 3,5% (3,4 a 3,6) | 2,2% (2,1 a 2,4) | 2,4% (2,3 a 2,5) | 0,1% (0,0 a 0,1) | 2,1% (2,0 a 2,3) |
| Jugador clásico, en parejas · no quiere el truco | 73,3% (72,8 a 73,8) | 71,2% (70,3 a 72,2) | 71,3% (70,3 a 72,2) | 67,5% (66,6 a 68,3) | 71,6% (70,7 a 72,5) |
| Jugador clásico, en parejas · no quiere el envido | 76,1% (75,5 a 76,8) | 76,8% (75,8 a 77,7) | 76,3% (75,4 a 77,3) | 76,3% (75,7 a 77,0) | 75,7% (74,7 a 76,6) |
| Jugador clásico, en parejas · se va al mazo, por turno | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) |
| IA de mano a mano · no quiere el truco | 51,9% (51,1 a 52,7) | 57,3% (55,9 a 58,6) | 54,6% (53,2 a 56,0) | 52,9% (31,0 a 73,8), solo 17 casos | 42,6% (41,0 a 44,1) |
| IA de mano a mano · no quiere el envido | 52,6% (51,9 a 53,2) | 8,2% (7,8 a 8,7) | 8,0% (7,6 a 8,5) | 8,2% (8,0 a 8,6) | 5,8% (5,5 a 6,2) |
| IA de mano a mano · se va al mazo, por turno | 9,3% (9,1 a 9,4) | 5,6% (5,3 a 5,8) | 6,2% (6,0 a 6,5) | 5,4% (5,1 a 5,7) | 6,4% (6,2 a 6,7) |
| Bot de teoría de juegos · no quiere el truco | 39,0% (38,2 a 39,8) | 40,1% (38,7 a 41,5) | 41,9% (40,5 a 43,3) | 34,6% (32,4 a 36,9) | 35,8% (34,3 a 37,3) |
| Bot de teoría de juegos · no quiere el envido | 53,6% (52,9 a 54,3) | 54,8% (53,8 a 55,7) | 53,6% (52,6 a 54,5) | 54,0% (53,4 a 54,7) | 53,9% (53,0 a 54,9) |
| Bot de teoría de juegos · se va al mazo, por turno | 9,2% (9,1 a 9,4) | 11,3% (11,0 a 11,6) | 11,0% (10,7 a 11,3) | 15,8% (15,4 a 16,2) | 9,7% (9,4 a 10,0) |
| Jugador clásico, mano a mano · no quiere el truco | 78,3% (77,4 a 79,1) | 76,5% (75,1 a 77,9) | 77,0% (75,6 a 78,3) | 76,3% (75,2 a 77,5) | 77,3% (76,0 a 78,6) |
| Jugador clásico, mano a mano · no quiere el envido | 82,6% (81,9 a 83,3) | 83,6% (82,6 a 84,5) | 82,4% (81,4 a 83,4) | 82,8% (82,1 a 83,5) | 83,2% (82,2 a 84,2) |
| Jugador clásico, mano a mano · se va al mazo, por turno | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) | 0,0% (0,0 a 0,0) |

Con el rival en 29, cualquier rechazo o mazo pierde el partido en el acto. Yendo 27 contra 29, la IA con señas no quiere el truco el 42,9% de las veces, casi igual que a 0 a 0 (45,9%). En 29 a 29 casi nunca lo rechaza (0,6%), y el envido sí lo cuida: lo rechaza el 53,8% de las veces a 0 a 0 y alrededor del 6% con el rival en 29. Por qué distingue 29 a 29 y no 27 a 29 no está medido: en puntos, un truco rechazado cuesta lo mismo en los dos marcadores. En 29 a 29 casi no se canta truco (845 respuestas en 25.000 manos), así que son pocas situaciones y distintas de las de siempre. El bot de teoría de juegos no distingue estos marcadores: su abstracción solo sabe si a cada uno le faltan menos de 16 puntos (`need_edges: [16]`). El jugador clásico no mira el marcador.

| Bot | Gana desde 27 a 29 | Según la tabla |
|---|---|---|
| IA con señas | 18,4% (17,4 a 19,5) | 18,6% |
| IA con espías | 18,7% (17,6 a 19,8) | - |
| IA sin señas | 18,8% (17,8 a 19,9) | - |
| Jugador clásico, en parejas | 19,1% (18,0 a 20,2) | - |
| IA de mano a mano | 15,5% (14,6 a 16,6) | 15,0% |
| Bot de teoría de juegos | 17,2% (16,1 a 18,2) | - |
| Jugador clásico, mano a mano | 14,5% (13,6 a 15,5) | - |

Desde 0 a 0 y desde 29 a 29 cada bot gana cerca del 50% de las veces, porque juega contra sí mismo y los errores de los dos lados se compensan; desde 10 a 29 no gana nunca, salvo el jugador clásico en parejas, una vez en 5.000. Para comparar dos modelos hay que fijar el rival con `--rival`, como en el experimento.

```bash
python scripts/medir_finales.py --agente ppo:runs_largo/parejas_senas/last.pt --manos 20000 --partidos 5000 --tabla configs/probabilidad_ganar_parejas.json --json runs_largo/finales/parejas_senas.json
python scripts/medir_finales.py --agente ppo:runs_largo/parejas_espias/last.pt --manos 20000 --partidos 5000 --json runs_largo/finales/parejas_espias.json
python scripts/medir_finales.py --agente ppo:runs_largo/parejas_sin_senas/last.pt --manos 20000 --partidos 5000 --json runs_largo/finales/parejas_sin_senas.json
python scripts/medir_finales.py --agente heuristic --players 4 --manos 20000 --partidos 5000 --json runs_largo/finales/clasico_parejas.json
python scripts/medir_finales.py --agente ppo:runs_largo/duelo/last.pt --manos 20000 --partidos 5000 --tabla configs/probabilidad_ganar_mano_a_mano.json --json runs_largo/finales/duelo.json
python scripts/medir_finales.py --agente cfr:runs_largo/cfr/heads_up.npz --manos 20000 --partidos 5000 --json runs_largo/finales/teoria_de_juegos.json
python scripts/medir_finales.py --agente heuristic --players 2 --manos 20000 --partidos 5000 --json runs_largo/finales/clasico_mano_a_mano.json
```

Cada una tarda entre 13 y 67 segundos con 2 procesos. El código está en `agents/equity.py` (tabla, programación dinámica, remuestreo y figura), `agents/simulate.py` (juega muchas manos a la vez con la red evaluada por lotes), `agents/finales.py` y `scripts/equity.py`, `scripts/medir_finales.py`. Los tests están en `tests/test_equity.py`, `tests/test_reward_mode.py` y `tests/test_finales.py`.

### Señas simultáneas, barrido de espías y explotabilidad

Los tres experimentos van en `entrenar_experimentos.bat`, del paso 6 al 21 (los pasos 1 a 5 son la recompensa por partido de arriba y su medición). Lo que sigue es qué mide cada uno, por qué importa, qué dio y cómo correrlo.

**Señas simultáneas: cuánto vale el diálogo.** Hoy la ronda de señas va en orden desde el mano y cada uno ve la seña de su compañero apenas se hace, así que el tercero y el pie eligen la suya después de ver la de su compañero. Con `simultaneous_signals: true` en las reglas nadie ve ninguna seña hasta que termina la ronda; al terminar, cada uno ve la de su compañero y los rivales espían con la misma probabilidad y el mismo sorteo que hoy (las vistas se reparten en el mismo orden desde el mano, así que con las mismas señas queda exactamente lo mismo que en orden). Con `false`, que es el valor por defecto, el motor no cambia en nada, ni en el orden en que usa el generador aleatorio. Los checkpoints viejos no tienen la clave y cargan con `false` (`Rules.from_dict`). Se entrenan 10 semillas con la configuración de `configs/ppo_semillas.yaml` (red de 256, 800 iteraciones) y rivales que ven el 20% de los gestos, y se comparan con 10 semillas en orden, también con 20%: bits por lugar en la ronda, cuánto depende la seña del que habla segundo en cada pareja (tercero y pie) de la de su compañero, y partidos ganados contra el clásico. Con señas simultáneas esa dependencia tendría que quedar cerca de cero (solo queda lo que se parecen las cartas de los dos), así que lo que cambie en los bits y en los partidos es lo que aporta el diálogo.

| Ronda (10 semillas, 20% de espionaje) | Bits sobre la mejor carta | Bits sobre el envido | Dependencia de la seña del compañero (bits) | Gana contra el clásico |
|---|---|---|---|---|
| En orden | 0,17 (0,03 a 0,43) | 0,19 (0,07 a 0,72) | 0,068 (0,000 a 0,326) | 71,2% (67,3 a 77,3) |
| Simultánea | 0,25 (0,02 a 0,84) | 0,21 (0,04 a 0,63) | 0,002 (0,000 a 0,005) | 68,6% (60,8 a 72,2) |

Media de las 10 semillas; entre paréntesis, la menor y la mayor. Las semillas 0 a 2 son las del barrido y las 3 a 9 se agregaron después con el mismo comando. La dependencia de la seña del compañero cae a casi cero, que era el control de que el cambio de reglas hace lo que tiene que hacer. En partidos ganados, las simultáneas quedan −2,6 (entre −5,8 y +0,5) puntos porcentuales contra las que hablan en orden (intervalo de Welch al 95% sobre las semillas): la media favorece al diálogo, pero el intervalo incluye el cero. Los bits varían tanto entre semillas que tampoco se puede afirmar una diferencia. No prueba que la ventaja no exista en redes más grandes.

**Barrido de espionaje.** Hoy hay dos puntos: la IA con señas (los rivales ven el 20% de los gestos) y la IA con espías (el 50%). El barrido entrena 3 semillas en cada uno de 0%, 10%, 20%, 35%, 50% y 75%, con la misma configuración de `ppo_semillas.yaml`. Para cada corrida, `scripts/barrido_espias.py` juega 20.000 rondas de señas y mide la información que pasa la seña sobre la mejor carta y sobre el envido en cuatro tramos (menos de 20, 20 a 26, 27 a 29, 30 o más), las dos por lugar en la ronda, porque cada lugar usa su propio diccionario:

$$
I(S;C \mid P) = \sum_{p} \Pr(P = p)\, I(S;C \mid P = p)
$$

donde S es la seña, C la mejor carta (o el tramo de envido) y P el lugar en la ronda. También juega 1.000 partidos duplicados contra el clásico con las reglas con que se entrenó cada corrida. Junta las semillas por valor de espionaje con media, desvío, mínimo y máximo. Importa porque con seis puntos se ve la forma de la curva: si lo que dicen sobre la carta cae de golpe o de a poco, y si el envido aguanta más que la carta, como pasó en la pareja con espías. Estas corridas son mucho más chicas que las del README (red de 256 y unos 2 millones de manos, contra red de 512 y 15,4 millones de la principal corta), así que sirven para comparar entre sí los valores de espionaje, no para poner sus números al lado de los de la IA con señas o la de espías. Lo mismo vale para las señas simultáneas. Además, al juntar las semillas, el intervalo de Wilson de los partidos ganados solo mide el azar de los partidos: la diferencia entre semillas se ve en el desvío, el mínimo y el máximo.

| Espionaje | Bits sobre la mejor carta | Bits sobre el envido | Gana contra el clásico |
|---|---|---|---|
| 0% | 0,22 (0,15 a 0,32) | 0,30 (0,20 a 0,41) | 73,7% (72,3 a 74,7) |
| 10% | 0,39 (0,22 a 0,67) | 0,23 (0,15 a 0,32) | 70,0% (68,3 a 71,9) |
| 20% | 0,17 (0,04 a 0,42) | 0,12 (0,09 a 0,14) | 69,9% (67,3 a 74,1) |
| 35% | 0,14 (0,09 a 0,21) | 0,05 (0,01 a 0,08) | 71,1% (65,1 a 77,0) |
| 50% | 0,11 (0,01 a 0,23) | 0,04 (0,01 a 0,05) | 70,4% (69,0 a 72,7) |
| 75% | 0,02 (0,00 a 0,05) | 0,01 (0,00 a 0,03) | 70,4% (66,8 a 75,7) |

Media de las 3 semillas; entre paréntesis, la menor y la mayor. El envido baja en cada paso. La mejor carta termina casi en cero, pero no baja pareja: el pico en 10% lo empuja una semilla con 0,67 bits. En este barrido el envido **no** aguanta más que la carta, al revés de lo que pasó en la pareja con espías de la corrida larga. Los partidos ganados contra el clásico no siguen al espionaje: las medias van de 69,9% a 73,7%, y las semillas de un mismo nivel se separan tanto o más que eso.

![Bits que pasa la seña según el espionaje](docs/img/barrido_espias.png)

**Explotabilidad.** El clásico es una vara floja y las IA quedan muy parejas entre sí. Lo que mira alguien de aprendizaje por refuerzo es cuánto le saca a cada IA congelada el mejor rival posible. Con `fixed_opponent` en la configuración (`ppo:<checkpoint>`, `cfr:<npz>` o `heuristic`), en todas las manos el otro equipo es ese rival, que nunca se actualiza, y no se usa el pool de fotos. Si el rival es una red, se evalúa por lotes como el resto; el bot de teoría de juegos y el clásico se piden de a una acción con `Agent.act`, que en una corrida mínima resultó más rápido que la red rival (juntar manos contra el clásico tardó 0,6 veces lo que contra la IA con señas, y contra el bot de teoría de juegos 0,8 veces lo que contra la IA de mano a mano). El explotador es una red de 512 por 3 capas, como los rivales, que arranca con los pesos del propio rival (`init_from`) y con un paso de aprendizaje que baja de 1·10⁻⁴ a 2·10⁻⁵. Contra el bot de teoría de juegos arranca de la IA de mano a mano, y contra el clásico, de la IA con señas. Así empieza empatando con su rival cuando es una copia suya, o ganándole en los otros dos casos: la IA de mano a mano le gana al bot de teoría de juegos el 54,0% (entre 51,8% y 56,2%) y la IA con señas al clásico el 76,9% (entre 75,0% y 78,7%). Lo que sube por encima de ese punto de partida mide cuánto se lo puede explotar; arrancando de cero, en pocas iteraciones podría no llegar ni a empatar y la medición no diría nada. Juega con las reglas con que se entrenó su rival: si no coinciden, el entrenamiento corta con un error. La evaluación periódica suma la tasa contra el rival fijo (`vs_fixed` en `eval.jsonl` y `win_vs_fixed` en `metrics.csv`, 100 partidos duplicados cada 50 iteraciones). Al terminar, `comparar.py` mide 2.000 partidos duplicados contra el rival. Para los dos explotadores que no arrancan de una copia de su rival, también mide su punto de partida (`vs_rival_inicio.json`) con los mismos repartos, porque usa la misma semilla y la misma cantidad de procesos; para los otros cuatro el punto de partida es 50% exacto, porque juegan contra sí mismos. `scripts/explotabilidad.py` arma la tabla (rival, dónde arrancó, tasa del explotador con intervalo de Wilson, cuánto subió con el intervalo de Newcombe para una diferencia de proporciones, iteraciones) y la figura con las curvas de aprendizaje, que empiezan en el punto de partida. La tasa es una cota inferior: un explotador más largo puede sacarle más. El clásico es el control: ahí el explotador tendría que ganar mucho.

| Rival | Dónde arrancó | Explotador al terminar | Cuánto subió (puntos porcentuales) | Iteraciones |
|---|---|---|---|---|
| IA con señas | 50% | 64,2% (62,1 a 66,3) | +14,2 (12,1 a 16,3) | 1.800 |
| IA con espías | 50% | 65,5% (63,4 a 67,6) | +15,6 (13,4 a 17,6) | 1.800 |
| IA sin señas | 50% | 74,9% (72,9 a 76,7) | +24,9 (22,9 a 26,7) | 1.800 |
| IA de mano a mano | 50% | 71,5% (69,4 a 73,4) | +21,4 (19,4 a 23,4) | 3.000 |
| Bot de teoría de juegos | 54,0% (51,8 a 56,2) | 66,2% (64,1 a 68,3) | +12,2 (9,2 a 15,2) | 3.000 |
| Jugador clásico | 75,1% (73,2 a 77,0) | 97,2% (96,4 a 97,8) | +22,1 (20,1 a 24,1) | 1.800 |

Entre paréntesis, los intervalos del 95%. Es una sola corrida por rival. Las de pareja entrenaron 1.800 iteraciones y las de mano a mano 3.000, así que las tasas de un grupo y otro no se comparan directo. Entre las tres IA en pareja, la más explotable es la que no usa señas.

![Partidos que gana cada explotador](docs/img/explotabilidad.png)

| Rival | Config | Iteraciones | Duración estimada |
|---|---|---|---|
| IA de mano a mano (`runs_largo/duelo/last.pt`) | `configs/explotador_duelo.yaml` | 3.000 | 32 minutos |
| Bot de teoría de juegos (`runs_largo/cfr/heads_up.npz`) | `configs/explotador_teoria_de_juegos.yaml` | 3.000 | 27 minutos |
| IA con señas (`runs_largo/parejas_senas/last.pt`) | `configs/explotador_senas.yaml` | 1.800 | 1 hora |
| IA sin señas (`runs_largo/parejas_sin_senas/last.pt`) | `configs/explotador_sin_senas.yaml` | 1.800 | 41 minutos |
| IA con espías (`runs_largo/parejas_espias/last.pt`) | `configs/explotador_espias.yaml` | 1.800 | 1 hora |
| Jugador clásico, en parejas | `configs/explotador_clasico.yaml` | 1.800 | 45 minutos |

Las duraciones salen de medir con una corrida mínima cuánto tarda juntar manos contra cada rival y escalarlo con las corridas de referencia en la misma PC (3.000 iteraciones de parejas con red de 512 en 1 hora 45, 6.000 de mano a mano en 1 hora 20). Las seis juntas, unas 4 horas 25.

```bash
python scripts/train_ppo.py --config configs/explotador_duelo.yaml
python scripts/comparar.py --a ppo:runs_experimentos/explotador_duelo/last.pt --b ppo:runs_largo/duelo/last.pt --players 2 --matches 2000 --workers 5 --json runs_experimentos/explotador_duelo/vs_rival.json
python scripts/explotabilidad.py
python scripts/train_seeds.py --config configs/ppo_semillas.yaml --seeds 0 1 2 --spy 0.2 --simultaneas --out runs_experimentos/barrido_espias/simultaneas_0.2/seed_{seed}
python scripts/train_seeds.py --config configs/ppo_semillas.yaml --seeds 0 1 2 --spy 0.35 --out runs_experimentos/barrido_espias/espias_0.35/seed_{seed}
python scripts/barrido_espias.py --workers 5
```

Las dos primeras líneas se repiten para cada rival (en `comparar.py`, `--players 2` para los de mano a mano, `--no-signals` para la IA sin señas, `--spy 0.5` para la IA con espías y sin `--b` para el clásico) y la de `train_seeds.py` para cada valor de `--spy`. `evaluate.py` y `comparar.py` aceptan `--simultaneas` para medir con señas simultáneas. Las salidas quedan en `runs_experimentos/explotabilidad/` (`explotabilidad.json` y `explotabilidad.png`) y en `runs_experimentos/barrido_espias/resultados/` (`barrido.json`, `bits_segun_espionaje.png` y `en_orden_vs_simultaneas.png`). `barrido_espias.py` guarda cada corrida analizada en `resultados/corridas/` y no la recalcula mientras el checkpoint siga siendo el mismo.

Cada corrida del barrido tarda unos 16 minutos, así que las señas simultáneas son unos 48 minutos y el barrido unas 4 horas 48. El `.bat` entrena las semillas 0 a 2; las 3 a 9 se corren aparte con `--seeds 3 4 5 6 7 8 9`, una vez con `--simultaneas` y otra sin, y con otra carpeta en `--out`. Las mediciones del final se estiman en menos de una hora: unos 3 minutos por cada `comparar.py` de 2.000 partidos, alrededor de un minuto por cada `medir_finales.py` y unos 10 minutos el análisis del barrido. Con la recompensa por partido, el `.bat` entero tarda unas 13 horas y media. El código está en `truco/engine.py` y `truco/rules.py` (señas simultáneas), `agents/ppo/train.py` y `agents/ppo/rollout.py` (rival fijo), `scripts/train_seeds.py`, `scripts/barrido_espias.py` y `scripts/explotabilidad.py`. Los tests están en `tests/test_encoding.py`, `tests/test_engine.py`, `tests/test_explotador.py`, `tests/test_barrido_espias.py` y `tests/test_bat_experimentos.py`.

## Créditos

PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), MCCFR (Lanctot et al., 2009), CFR lineal ([Brown y Sandholm, 2019](https://arxiv.org/abs/1809.04040)), comunicación emergente en juegos cooperativos ([Foerster et al., 2016](https://arxiv.org/abs/1605.06676)), sesgos para que la comunicación emerja ([Eccles et al., 2019](https://arxiv.org/abs/1912.05676)) y la prueba de cross-play ([Hu et al., 2020](https://arxiv.org/abs/2003.02979)). La demo corre sobre [Pyodide](https://pyodide.org/).
