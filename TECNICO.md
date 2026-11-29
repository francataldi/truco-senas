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
| Información de la seña sobre la mejor carta, 0 a 0, 20.000 manos | juntando posiciones 0,43 bits (bootstrap 0,427 a 0,438; nula p95 0,0005); condicionada a la posición 0,57; mano 0,42, segundo 0,47, tercero 0,66, pie 0,71 | `analyze_signals.py` (campo `por_posicion`) y `runs_largo/posiciones/parejas_senas.json` |
| Acierto sobre la mejor carta | sin seña 22,1%; con seña juntando posiciones 34,3%; por posición 35,8 · 31,4 · 42,8 · 43,0% (promedio 38,3%) | `acierto_carta` en `runs_largo/posiciones/parejas_senas.json` |
| Diccionario gesto × posición | tabla del README: para cada gesto con uso ≥ 2% en esa posición, el enunciado sobre la mano con p ≥ 0,4, lift ≥ 1,2 y máxima divergencia de Kullback-Leibler binaria contra la base; uso < 2% es "no la usa". Gesto de "nada": guiño 77% del mano, ojos cerrados 59% del segundo, boca a la derecha 48% del tercero. Bases: ancho o siete bravo 28%, tres 22%, dos o peor 50%, envido 27 o más 25% | `gestos[].significado` y `carta_base` en `runs_largo/posiciones/parejas_senas.json` |
| Diálogo: la seña depende de la del compañero | I(seña del tercero; seña del mano) 0,090 bits, pie y segundo 0,080. Tras "boca a la izquierda" del mano, el tercero hace boca a la derecha el 92% y cejas el 6% (30 o más de envido 94%); tras guiño o beso, boca a la derecha es "a lo sumo un dos" 100% y cejas "un tres" 51 y 53% | `respuesta` y `diccionario_segun_compañero` en el mismo JSON |
| Lo que entiende el compañero contra un rival | sobre la mejor carta del tercero: 0,79 bits condicionando a la seña del mano, 0,66 con la seña suelta; pie 0,77 y 0,71 | `compañero_carta` y `rival_ve_solo_esta_carta` en el mismo JSON |
| Marcador 15 a 15 | por posición 0,51 bits (juntando 0,37); tercero y pie con el mismo diccionario que a 0 a 0; beso del mano 43% sin significado claro; el segundo hace lengua afuera el 69%. Lo que decía antes el README ("a 15 a 15, ojos cerrados pasa a anunciar envido") venía del modelo corto y no se sostiene con el largo | `figura_posiciones.py --marcador 15 15` |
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
| Cross-play entre 5 semillas de 800 iteraciones (*corta*) | self-play 70% contra el heurístico, cross-play 57%, señas mezcladas 60%; acuerdo de diccionarios 18% (azar 20%), 55% con la mejor permutación | `crossplay.py` sobre `runs/` |
| Controles sin bonus, sin auxiliar y sin ninguno (*corta*) | acierto 37 · 27 · 37% (principal corta 41%); escuchar 14 · 14 · 13 pts (principal corta 16) | `entrenar_controles.bat` |
| Diccionario de la principal corta (*corta*) | boca a la derecha anunciaba un ancho el 70% de las veces | `runs/parejas_senas/senas/diccionario.json` |

El "significado" de cada gesto se elige entre enunciados fijos (tiene un ancho; un siete bravo; un ancho o un siete bravo; su mejor carta es un tres; a lo sumo un dos; ni ancho ni siete bravo; 30 o más, 27 o más, menos de 20 y menos de 27 de envido). "Tres o mejor" de la tabla de espías es la suma de las tres primeras categorías de `carta`. La información que ve un rival que pesca las dos señas es

$$
I(S_{\text{pie}}, S_{\text{segundo}};\, H_{\text{pie}}) = I(S_{\text{segundo}};\, H_{\text{pie}}) + I(S_{\text{pie}};\, H_{\text{pie}} \mid S_{\text{segundo}})
$$

y como la seña del segundo no dice nada de la mano del pie, coincide con lo que entiende el compañero.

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
python scripts/figura_fuentes.py --json runs_largo/comparaciones/senas_vs_clasico.json runs_largo/comparaciones/sin_senas_vs_clasico.json runs_largo/comparaciones/espias_vs_clasico.json --nombres "IA con señas" "IA sin señas" "IA con espías" --titulo "De dónde sacan los puntos las IA contra el jugador clásico" --out docs/img/fuentes_vs_clasico.png
python scripts/figura_fuentes.py --json runs_largo/comparaciones/duelo_vs_clasico.json runs_largo/comparaciones/teoria_de_juegos_vs_clasico.json --nombres "IA de mano a mano" "Bot de teoría de juegos" --titulo "Mano a mano contra el jugador clásico" --out docs/img/fuentes_mano_a_mano.png
```

`dist_a` es la distribución de gestos de esa pareja (`marginal_a` en su `ablaciones.json`): las señas del compañero se reemplazan por un gesto sorteado con esas frecuencias, así que llegan con el aspecto de siempre pero sin información. `comparar.py` cuenta como "mentira" un envido cantado con menos de 25 o un truco cantado sin ninguna carta mejor que un dos entre las que le quedan. Las fuentes de puntos son exactas: envido, mano ganada con las cartas (con o sin truco), truco no querido y mazo suman los puntos de cada mano.

Lo que falta medir con las corridas largas:

- El cross-play entre semillas y los tres controles sin ayudas se entrenaron solo cortos.
- En la liga 1 contra 1, la IA de mano a mano corta y el MCCFR corto no entraron: `league.py` los identifica por nombre (`duelo@final`, `cfr_heads_up`) y quedan pisados por los largos. La comparación larga contra corta está en `*_largo_vs_corto.json`.
- Por qué la pareja con espías no aprende a hacer un gesto fijo, si hacerlo no le cuesta partidos (señalar −3 pts, IC −6 a 0).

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
| Entrenar las tres corridas principales y el MCCFR | `entrenar_principales.bat` |
| Toda la investigación: semillas, MCCFR, ablaciones, cross-play, liga y reporte. Necesita antes `entrenar_principales.bat` | `investigacion.bat` |
| Controles sin bonus, sin cabeza auxiliar y sin ninguno, más su análisis, en `runs_experimentos/` | `entrenar_controles.bat` |
| Solo el análisis de esos controles; si se corta, retoma | `analizar_controles.bat` |
| Entrenar todo más largo y explicar quién le gana a quién: primero la IA con señas con 4 veces más manos (unas 7 horas y media), después una IA de mano a mano, las otras dos IA en pareja y el bot de teoría de juegos con 5 veces más repartos, y después diccionarios, mediciones contra el clásico, ablaciones, comparaciones de puntos, figuras, ligas y reporte, todo en `runs_largo/`. Tarda alrededor de un día; si se corta, se vuelve a abrir y sigue | `entrenar_todo.bat` |
| Que Windows no se suspenda mientras algo corre, sin tocar la configuración de energía. Los bats largos ya lo abren solos | `mantener_despierta.bat` |
| Demo local con servidor | `python scripts/serve.py --open` |
| Armar la demo estática para GitHub Pages | `python scripts/build_web.py --runs runs --dictionaries runs/reporte` |

Los `.bat` son para Windows y encuentran solos un Python con torch y CUDA (`scripts/buscar_python.bat`). Cada línea es un comando de Python que corre igual en Linux o macOS cambiando `\` por `/`.

## Qué hay en el repo

```
truco/              motor: cartas, reglas, mano y partida, codificación, máscara de acciones
truco/web/          frontend de la demo: HTML, CSS y JS sin build, con las cartas dibujadas en SVG
agents/
  heuristic.py      jugador clásico con las señas de siempre del truco
  ppo/              red, rollouts en paralelo, PPO, agente y versión numpy sin torch
  cfr.py            MCCFR con abstracción compacta y tabla en memoria compartida
  behavior.py       fuentes de puntos y comportamiento de cada bot
  signal_analysis.py, ablations.py, crossplay.py, league.py, report.py, stats.py
demo/               servicio de partidas, mente del agente y diccionarios, FastAPI y backend para Pyodide
scripts/            entrenar, evaluar, comparar, analizar, jugar, servir y publicar
configs/            corridas principales, controles, largas, mano a mano y prueba en CPU
docs/               demo publicada en GitHub Pages e imágenes del README
tests/              156 tests, también en CI sobre Ubuntu y Windows
```

## Créditos

PPO ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347)), MCCFR (Lanctot et al., 2009), CFR lineal ([Brown y Sandholm, 2019](https://arxiv.org/abs/1809.04040)), comunicación emergente en juegos cooperativos ([Foerster et al., 2016](https://arxiv.org/abs/1605.06676)), sesgos para que la comunicación emerja ([Eccles et al., 2019](https://arxiv.org/abs/1912.05676)) y la prueba de cross-play ([Hu et al., 2020](https://arxiv.org/abs/2003.02979)). La demo corre sobre [Pyodide](https://pyodide.org/).
